// Shared library wrapper for strategy_3
// Strips stdin/stdout I/O, exposes get_action() via extern "C"

#include <cmath>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <string>
#include <cstring>
#include "json.hpp"

using json = nlohmann::json;

// ── Game constants ──────────────────────────────────────────────────────────
static constexpr double MAX_ACCEL       = 5.0;
static constexpr double MAX_VELOCITY    = 15.0;
static constexpr double PUSH_RANGE_EDGE = 50.0;
static constexpr double BASE_RADIUS     = 100.0;
static constexpr double SHIP_RADIUS     = 15.0;
static constexpr double PUSH_ANGLE      = M_PI / 4.0;
static constexpr double PUSH_FORCE_MAX  = 2000.0;
static constexpr double DT              = 0.1;
static constexpr double PUSH_EDGE_DIST  = 10.0;
static constexpr double OUR_PUSH_FORCE  = PUSH_FORCE_MAX * (1.0 - PUSH_EDGE_DIST / PUSH_RANGE_EDGE);
static constexpr double RELEASE_FWD_THRESH = 14.0;

static double ast_radius(const std::string& sz) {
    if (sz == "large")  return 20.0;
    if (sz == "medium") return 10.0;
    return 5.0;
}
static double ast_mass(const std::string& sz) {
    if (sz == "large")  return 30.0;
    if (sz == "medium") return 20.0;
    return 15.0;
}
static int ast_points(const std::string& sz) {
    if (sz == "large")  return 20;
    if (sz == "medium") return 10;
    return 5;
}

struct Vec2 {
    double x = 0, y = 0;
    double length()    const { return std::sqrt(x*x + y*y); }
    Vec2 normalized(double mag = 1.0) const {
        double len = length();
        if (len < 1e-9) return {0, 0};
        return {x / len * mag, y / len * mag};
    }
};
Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
Vec2 operator*(Vec2 a, double s) { return {a.x * s, a.y * s}; }

double dot  (Vec2 a, Vec2 b) { return a.x*b.x + a.y*b.y; }
double cross(Vec2 a, Vec2 b) { return a.x*b.y - a.y*b.x; }
double dist (Vec2 a, Vec2 b) { return (a - b).length(); }

Vec2 rotate(Vec2 v, double angle) {
    double c = std::cos(angle), s = std::sin(angle);
    return {v.x*c - v.y*s, v.x*s + v.y*c};
}

static double push_range_cc(const std::string& sz) {
    return PUSH_RANGE_EDGE + SHIP_RADIUS + ast_radius(sz);
}
static double push_dist_cc(const std::string& sz) {
    return SHIP_RADIUS + ast_radius(sz) + PUSH_EDGE_DIST;
}

Vec2 nearest_push_zone_point(Vec2 pos, Vec2 apos, Vec2 behind, double prange) {
    Vec2 from_ast = (pos - apos).normalized();
    double angle = std::atan2(cross(behind, from_ast), dot(behind, from_ast));
    double clamped = std::max(-PUSH_ANGLE, std::min(PUSH_ANGLE, angle));
    return apos + rotate(behind, clamped) * prange;
}

bool in_push_zone(Vec2 pos, Vec2 apos, Vec2 behind, double prange) {
    Vec2 d = pos - apos;
    if (d.length() > prange) return false;
    double angle = std::atan2(cross(behind, d.normalized()), dot(behind, d.normalized()));
    return std::abs(angle) <= PUSH_ANGLE;
}

Vec2 navigate(Vec2 pos, Vec2 target, Vec2 obs, double obs_r) {
    Vec2   to_t = target - pos;
    double tlen = to_t.length();
    Vec2   tn   = to_t.normalized();
    double raw  = dot(obs - pos, tn);
    double proj = raw < 0.0 ? 0.0 : (raw > tlen ? tlen : raw);
    Vec2   closest = pos + tn * proj;
    if (dist(closest, obs) < obs_r) {
        Vec2 p1 = {-tn.y, tn.x};
        Vec2 p2 = { tn.y,-tn.x};
        Vec2 away = (pos - obs).normalized();
        Vec2 perp = dot(away, p1) >= 0 ? p1 : p2;
        return (obs + perp * (obs_r + 5.0) - pos).normalized(MAX_ACCEL);
    }
    return to_t.normalized(MAX_ACCEL);
}

bool will_score_at(Vec2 apos, Vec2 avel, Vec2 base,
                   double fwd_thresh = RELEASE_FWD_THRESH, double drift_ratio = 0.70) {
    Vec2   to_base = (base - apos).normalized();
    double fwd = dot(avel, to_base);
    if (fwd < fwd_thresh) return false;
    Vec2   perp = {-to_base.y, to_base.x};
    double lat  = std::abs(dot(avel, perp));
    double d    = dist(apos, base);
    double drift = lat * (d / fwd);
    return drift < BASE_RADIUS * drift_ratio;
}

double estimate_push_ticks(const std::string& sz, double current_baseward) {
    double accel_per_tick = OUR_PUSH_FORCE * DT / ast_mass(sz);
    double need = 14.5 - current_baseward;
    if (need <= 0) return 0;
    return std::ceil(need / accel_per_tick);
}

struct AstInfo {
    int id;
    Vec2 pos, vel;
    std::string size;
    int points;
    double dist_our, dist_opp;
    double baseward, opp_baseward;
    bool scoring_ours, scoring_theirs, opp_pushing, corner;
};
struct ShipInfo { int id; Vec2 pos, vel; };

enum class State { SEEKING, PUSHING };

// ── Persistent state across ticks ───────────────────────────────────────────
struct S3State {
    bool initialized = false;
    int player_index;
    double width, height;
    Vec2 our_base, opp_base;
    Vec2 corners[4];
    std::unordered_map<int, State> ship_states;
    std::unordered_map<int, int> ship_targets;
};

static S3State g_state;

static bool near_corner(Vec2 p) {
    for (int i = 0; i < 4; i++)
        if (dist(p, g_state.corners[i]) < 50.0) return true;
    return false;
}

// Output buffer
static std::string g_output;

extern "C" {

void s3_init(const char* init_json) {
    auto init = json::parse(init_json);
    g_state.player_index = init["player_index"].get<int>();
    g_state.width  = init["width"].get<double>();
    g_state.height = init["height"].get<double>();
    g_state.our_base = {g_state.player_index == 0 ? 0.0 : g_state.width, g_state.height / 2.0};
    g_state.opp_base = {g_state.player_index == 0 ? g_state.width : 0.0, g_state.height / 2.0};
    g_state.corners[0] = {0, 0};
    g_state.corners[1] = {g_state.width, 0};
    g_state.corners[2] = {0, g_state.height};
    g_state.corners[3] = {g_state.width, g_state.height};
    g_state.ship_states.clear();
    g_state.ship_targets.clear();
    g_state.initialized = true;
}

const char* s3_get_action(const char* state_json) {
    auto gs = json::parse(state_json);
    auto& width = g_state.width;
    auto& height = g_state.height;
    auto& our_base = g_state.our_base;
    auto& opp_base = g_state.opp_base;

    // Parse opponent ships
    std::vector<ShipInfo> opp_ships;
    if (gs.contains("opponent") && gs["opponent"].contains("ships")) {
        for (auto& os : gs["opponent"]["ships"]) {
            ShipInfo si;
            si.id  = os["id"].get<int>();
            si.pos = {os["position"]["x"].get<double>(), os["position"]["y"].get<double>()};
            si.vel = {0, 0};
            if (os.contains("velocity"))
                si.vel = {os["velocity"]["x"].get<double>(), os["velocity"]["y"].get<double>()};
            opp_ships.push_back(si);
        }
    }

    // Parse asteroids
    std::vector<AstInfo> asts;
    std::unordered_map<int, size_t> ast_idx;
    for (auto& a : gs["asteroids"]) {
        AstInfo ai;
        ai.id   = a["id"].get<int>();
        ai.pos  = {a["position"]["x"].get<double>(), a["position"]["y"].get<double>()};
        ai.vel  = {a["velocity"]["x"].get<double>(), a["velocity"]["y"].get<double>()};
        ai.size = a["size"].get<std::string>();
        ai.points = ast_points(ai.size);
        ai.corner = near_corner(ai.pos);
        ai.dist_our = dist(ai.pos, our_base);
        ai.dist_opp = dist(ai.pos, opp_base);
        Vec2 to_ours = (our_base - ai.pos).normalized();
        Vec2 to_opp  = (opp_base - ai.pos).normalized();
        ai.baseward     = dot(ai.vel, to_ours);
        ai.opp_baseward = dot(ai.vel, to_opp);
        ai.scoring_ours   = will_score_at(ai.pos, ai.vel, our_base);
        ai.scoring_theirs = will_score_at(ai.pos, ai.vel, opp_base);
        ai.opp_pushing = false;
        double pr = push_range_cc(ai.size);
        for (auto& os : opp_ships) {
            double d = dist(os.pos, ai.pos);
            if (d <= pr + 10.0 && ai.opp_baseward > 1.0) { ai.opp_pushing = true; break; }
            if (d < 150.0 && os.vel.length() > 3.0) {
                if (dot(os.vel.normalized(), (ai.pos - os.pos).normalized()) > 0.8) {
                    ai.opp_pushing = true; break;
                }
            }
        }
        ast_idx[ai.id] = asts.size();
        asts.push_back(ai);
    }

    // Parse our ships
    std::vector<ShipInfo> our_ships;
    for (auto& s : gs["player"]["ships"]) {
        ShipInfo si;
        si.id  = s["id"].get<int>();
        si.pos = {s["position"]["x"].get<double>(), s["position"]["y"].get<double>()};
        si.vel = {0, 0};
        if (s.contains("velocity"))
            si.vel = {s["velocity"]["x"].get<double>(), s["velocity"]["y"].get<double>()};
        our_ships.push_back(si);
        if (!g_state.ship_states.count(si.id))
            g_state.ship_states[si.id] = State::SEEKING;
    }

    // Global greedy assignment
    struct Candidate { int sid, aid; double score; };
    std::vector<Candidate> cands;
    for (auto& si : our_ships) {
        if (g_state.ship_states[si.id] == State::PUSHING && g_state.ship_targets.count(si.id)) {
            int tid = g_state.ship_targets[si.id];
            if (ast_idx.count(tid)) {
                auto& ai = asts[ast_idx[tid]];
                if (!ai.corner && !ai.scoring_ours && !ai.scoring_theirs)
                    cands.push_back({si.id, tid, 1e9});
            }
        }
        for (auto& ai : asts) {
            if (ai.corner || ai.scoring_ours || ai.scoring_theirs) continue;
            Vec2 to_base = (our_base - ai.pos).normalized();
            Vec2 behind  = to_base * -1.0;
            double pdist = push_dist_cc(ai.size);
            Vec2 push_pt = ai.pos + behind * pdist;
            double approach = dist(si.pos, push_pt) / (MAX_VELOCITY * 0.75);
            double pticks = estimate_push_ticks(ai.size, ai.baseward);
            double total = std::max(approach + pticks, 1.0);
            double score = ai.points / total;
            if (ai.baseward > 3.0) score *= 1.0 + std::min(ai.baseward / MAX_VELOCITY, 1.0) * 0.5;
            if (ai.opp_pushing) score *= 2.0;
            double our_d = dist(si.pos, ai.pos);
            for (auto& os : opp_ships) {
                if (dist(os.pos, ai.pos) < our_d * 0.5 && !ai.opp_pushing) { score *= 0.4; break; }
            }
            if (ai.dist_our < ai.dist_opp) score *= 1.15;
            cands.push_back({si.id, ai.id, score});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
    std::unordered_set<int> used_ships, used_asts;
    std::unordered_map<int, int> assignment;
    for (auto& c : cands) {
        if (used_ships.count(c.sid) || used_asts.count(c.aid)) continue;
        assignment[c.sid] = c.aid;
        used_ships.insert(c.sid);
        used_asts.insert(c.aid);
    }

    // Execute per-ship
    json commands = json::array();
    for (auto& si : our_ships) {
        State& state = g_state.ship_states[si.id];
        if (state == State::PUSHING) {
            bool gone = !assignment.count(si.id);
            bool changed = !gone && g_state.ship_targets.count(si.id) && assignment[si.id] != g_state.ship_targets[si.id];
            if (gone || changed) state = State::SEEKING;
        }
        if (assignment.count(si.id)) g_state.ship_targets[si.id] = assignment[si.id];

        Vec2 acc = {0, 0};
        bool push_flag = false;

        if (assignment.count(si.id) && ast_idx.count(assignment[si.id])) {
            auto& ai = asts[ast_idx[assignment[si.id]]];
            double prange = push_range_cc(ai.size);
            double pdist  = push_dist_cc(ai.size);
            Vec2 to_base  = (our_base - ai.pos).normalized();
            Vec2 behind   = to_base * -1.0;
            bool inside   = in_push_zone(si.pos, ai.pos, behind, prange);

            if (state == State::SEEKING) {
                if (inside) { state = State::PUSHING; }
                else {
                    Vec2 naive_pt = nearest_push_zone_point(si.pos, ai.pos, behind, prange);
                    double eta = dist(si.pos, naive_pt) / (MAX_VELOCITY * 0.8);
                    Vec2 future_pos = ai.pos + ai.vel * std::min(eta, 20.0);
                    Vec2 fb = (our_base - future_pos).normalized() * -1.0;
                    Vec2 target = nearest_push_zone_point(si.pos, future_pos, fb, prange);
                    acc = navigate(si.pos, target, ai.pos, SHIP_RADIUS + ast_radius(ai.size) + 10.0);
                }
            }
            if (state == State::PUSHING) {
                bool released = !inside || ai.dist_our < BASE_RADIUS || will_score_at(ai.pos, ai.vel, our_base);
                if (released) { state = State::SEEKING; }
                else {
                    Vec2 perp = {-to_base.y, to_base.x};
                    double lat_vel = dot(ai.vel, perp);
                    double steer = lat_vel * 0.3;
                    double max_offset = pdist * std::sin(PUSH_ANGLE) * 0.8;
                    steer = std::max(-max_offset, std::min(max_offset, steer));
                    Vec2 ideal = ai.pos + behind * pdist + perp * steer;
                    acc = (ideal - si.pos).normalized(MAX_ACCEL);
                    push_flag = true;
                }
            }
        } else {
            Vec2 center = {width / 2.0, height / 2.0};
            if (dist(si.pos, center) > 50.0) acc = (center - si.pos).normalized(MAX_ACCEL * 0.5);
            state = State::SEEKING;
        }
        commands.push_back({{"ship_id", si.id}, {"acceleration", {{"x", acc.x}, {"y", acc.y}}}, {"push", push_flag}});
    }

    g_output = json{{"commands", commands}}.dump();
    return g_output.c_str();
}

void s3_reset() {
    g_state.ship_states.clear();
    g_state.ship_targets.clear();
}

} // extern "C"

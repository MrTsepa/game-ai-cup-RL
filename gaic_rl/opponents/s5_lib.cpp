// Shared library wrapper for strategy_5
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

// Push tuning
static constexpr double PUSH_EDGE_DIST      = 5.0;
static constexpr double OUR_PUSH_FORCE      = PUSH_FORCE_MAX * (1.0 - PUSH_EDGE_DIST / PUSH_RANGE_EDGE);
static constexpr double RELEASE_FWD_NORMAL  = 14.0;
static constexpr double RELEASE_FWD_ESCORT  = 14.5;
static constexpr double RELEASE_DIST_ESCORT = 250.0;

static constexpr double ENEMY_DISRUPTOR_DETECT = 350.0;

// ── Asteroid helpers ────────────────────────────────────────────────────────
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

// ── Vec2 ────────────────────────────────────────────────────────────────────
struct Vec2 {
    double x = 0, y = 0;
    double length()    const { return std::sqrt(x*x + y*y); }
    double length_sq() const { return x*x + y*y; }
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

// ── Push geometry ───────────────────────────────────────────────────────────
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

// ── Navigate with obstacle avoidance ────────────────────────────────────────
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

// ── Will asteroid score at a given base without help? ───────────────────────
bool will_score_at(Vec2 apos, Vec2 avel, Vec2 base,
                   double fwd_thresh, double drift_ratio = 0.70) {
    Vec2   to_base = (base - apos).normalized();
    double fwd = dot(avel, to_base);
    if (fwd < fwd_thresh) return false;
    Vec2   perp = {-to_base.y, to_base.x};
    double lat  = std::abs(dot(avel, perp));
    double d    = dist(apos, base);
    if (fwd < 1.0) return false;
    double drift = lat * (d / fwd);
    return drift < BASE_RADIUS * drift_ratio;
}

// ── Estimate push ticks ─────────────────────────────────────────────────────
double estimate_push_ticks(const std::string& sz, double current_baseward) {
    double accel_per_tick = OUR_PUSH_FORCE * DT / ast_mass(sz);
    double need = 14.5 - current_baseward;
    if (need <= 0) return 0;
    return std::ceil(need / accel_per_tick);
}

// ── Compute push direction considering disruptor avoidance ──────────────────
Vec2 compute_push_dir(Vec2 ast_pos, Vec2 our_base, Vec2 disruptor_pos, bool disruptor_active) {
    Vec2 to_base = (our_base - ast_pos).normalized();
    if (!disruptor_active) return to_base;

    Vec2 ast_to_base = our_base - ast_pos;
    double path_len = ast_to_base.length();
    if (path_len < 1.0) return to_base;

    Vec2 abn = ast_to_base.normalized();
    double proj = dot(disruptor_pos - ast_pos, abn);
    if (proj <= 0 || proj >= path_len) return to_base;

    Vec2 closest = ast_pos + abn * proj;
    double perp_d = dist(closest, disruptor_pos);

    if (perp_d < 120.0) {
        Vec2 perp_to_path = {-abn.y, abn.x};
        double side = dot(disruptor_pos - ast_pos, perp_to_path);
        double avoid_strength = (120.0 - perp_d) / 120.0;
        double avoid_angle = (side > 0 ? -1.0 : 1.0) * avoid_strength * 0.45;
        return rotate(to_base, avoid_angle);
    }
    return to_base;
}

// ── Data structs ────────────────────────────────────────────────────────────
struct AstInfo {
    int id;
    Vec2 pos, vel;
    std::string size;
    int points;
    double dist_our, dist_opp;
    double baseward;
    double opp_baseward;
    bool scoring_ours;
    bool scoring_theirs;
    bool opp_pushing;
    bool corner;
};

struct ShipInfo { int id; Vec2 pos, vel; };

enum class State { SEEKING, PUSHING };

// ── Persistent state across ticks ───────────────────────────────────────────
struct S5State {
    bool initialized = false;
    int player_index;
    double width, height;
    Vec2 our_base, opp_base;
    Vec2 corners[4];
    std::unordered_map<int, State> ship_states;
    std::unordered_map<int, int> ship_targets;
    int disruptor_ticks_seen = 0;
};

static S5State g_state;

static bool near_corner(Vec2 p) {
    for (int i = 0; i < 4; i++)
        if (dist(p, g_state.corners[i]) < 50.0) return true;
    return false;
}

// Output buffer
static std::string g_output;

extern "C" {

void s5_init(const char* init_json) {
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
    g_state.disruptor_ticks_seen = 0;
    g_state.initialized = true;
}

const char* s5_get_action(const char* state_json) {
    auto gs = json::parse(state_json);
    auto& width = g_state.width;
    auto& height = g_state.height;
    auto& our_base = g_state.our_base;
    auto& opp_base = g_state.opp_base;

    // ── Parse opponent ships ────────────────────────────────────────
    std::vector<ShipInfo> opp_ships;
    if (gs.contains("opponent") && gs["opponent"].contains("ships")) {
        for (auto& os : gs["opponent"]["ships"]) {
            ShipInfo si;
            si.id  = os["id"].get<int>();
            si.pos = {os["position"]["x"].get<double>(),
                      os["position"]["y"].get<double>()};
            si.vel = {0, 0};
            if (os.contains("velocity")) {
                si.vel = {os["velocity"]["x"].get<double>(),
                          os["velocity"]["y"].get<double>()};
            }
            opp_ships.push_back(si);
        }
    }

    // ── Detect enemy disruptor near our base ────────────────────────
    Vec2 enemy_disruptor_pos = {-999, -999};
    bool enemy_disruptor_now = false;
    for (auto& os : opp_ships) {
        double d = dist(os.pos, our_base);
        if (d < 200.0) {
            Vec2 to_center = Vec2{width / 2.0, height / 2.0} - os.pos;
            double speed_toward_center = dot(os.vel, to_center.normalized());
            bool is_camping = os.vel.length() < 8.0 || speed_toward_center < 3.0;
            if (is_camping) {
                if (!enemy_disruptor_now || d < dist(enemy_disruptor_pos, our_base)) {
                    enemy_disruptor_pos = os.pos;
                    enemy_disruptor_now = true;
                }
            }
        }
    }

    // Smoothed detection
    if (enemy_disruptor_now) {
        g_state.disruptor_ticks_seen = std::min(g_state.disruptor_ticks_seen + 1, 100);
    } else {
        g_state.disruptor_ticks_seen = std::max(g_state.disruptor_ticks_seen - 3, 0);
    }
    bool escort_mode = (g_state.disruptor_ticks_seen >= 20);

    double release_fwd = escort_mode ? RELEASE_FWD_ESCORT : RELEASE_FWD_NORMAL;

    // ── Parse asteroids ─────────────────────────────────────────────
    std::vector<AstInfo> asts;
    std::unordered_map<int, size_t> ast_idx;

    for (auto& a : gs["asteroids"]) {
        AstInfo ai;
        ai.id   = a["id"].get<int>();
        ai.pos  = {a["position"]["x"].get<double>(),
                   a["position"]["y"].get<double>()};
        ai.vel  = {a["velocity"]["x"].get<double>(),
                   a["velocity"]["y"].get<double>()};
        ai.size = a["size"].get<std::string>();
        ai.points = ast_points(ai.size);
        ai.corner = near_corner(ai.pos);

        ai.dist_our = dist(ai.pos, our_base);
        ai.dist_opp = dist(ai.pos, opp_base);

        Vec2 to_ours = (our_base - ai.pos).normalized();
        Vec2 to_opp  = (opp_base - ai.pos).normalized();
        ai.baseward     = dot(ai.vel, to_ours);
        ai.opp_baseward = dot(ai.vel, to_opp);

        ai.scoring_ours   = will_score_at(ai.pos, ai.vel, our_base, release_fwd);
        ai.scoring_theirs = will_score_at(ai.pos, ai.vel, opp_base, 14.0);

        // Detect opponent pushing
        ai.opp_pushing = false;
        double pr = push_range_cc(ai.size);
        for (auto& os : opp_ships) {
            double d = dist(os.pos, ai.pos);
            if (d <= pr + 10.0 && ai.opp_baseward > 1.0) {
                ai.opp_pushing = true;
                break;
            }
            if (d < 150.0 && os.vel.length() > 3.0) {
                Vec2 od = os.vel.normalized();
                Vec2 to_ast = (ai.pos - os.pos).normalized();
                if (dot(od, to_ast) > 0.8) {
                    ai.opp_pushing = true;
                    break;
                }
            }
        }

        ast_idx[ai.id] = asts.size();
        asts.push_back(ai);
    }

    // ── Parse our ships ─────────────────────────────────────────────
    std::vector<ShipInfo> our_ships;
    for (auto& s : gs["player"]["ships"]) {
        ShipInfo si;
        si.id  = s["id"].get<int>();
        si.pos = {s["position"]["x"].get<double>(),
                  s["position"]["y"].get<double>()};
        si.vel = {0, 0};
        if (s.contains("velocity")) {
            si.vel = {s["velocity"]["x"].get<double>(),
                      s["velocity"]["y"].get<double>()};
        }
        our_ships.push_back(si);
        if (!g_state.ship_states.count(si.id))
            g_state.ship_states[si.id] = State::SEEKING;
    }

    // ── Global greedy assignment ────────────────────────────────────
    struct Candidate { int sid, aid; double score; };
    std::vector<Candidate> cands;

    for (auto& si : our_ships) {
        // Strong preference to keep pushing current target
        if (g_state.ship_states[si.id] == State::PUSHING && g_state.ship_targets.count(si.id)) {
            int tid = g_state.ship_targets[si.id];
            if (ast_idx.count(tid)) {
                auto& ai = asts[ast_idx[tid]];
                if (!ai.corner && !ai.scoring_ours && !ai.scoring_theirs) {
                    cands.push_back({si.id, tid, 1e9});
                }
            }
        }

        for (auto& ai : asts) {
            if (ai.corner)          continue;
            if (ai.scoring_ours)    continue;
            if (ai.scoring_theirs)  continue;

            Vec2 push_dir = compute_push_dir(ai.pos, our_base, enemy_disruptor_pos, escort_mode);
            Vec2 behind  = push_dir * -1.0;
            double pdist = push_dist_cc(ai.size);
            Vec2 push_pt = ai.pos + behind * pdist;

            // Velocity-aware approach time
            double raw_d = dist(si.pos, push_pt);
            Vec2 dir_to_push = (push_pt - si.pos).normalized();
            double v_toward = dot(si.vel, dir_to_push);
            double eff_speed = std::max((v_toward + MAX_VELOCITY) * 0.5,
                                        MAX_VELOCITY * 0.25);
            double approach = raw_d / eff_speed;

            double pticks = estimate_push_ticks(ai.size, ai.baseward);

            // In escort mode, add escort time
            double escort_time = 0;
            if (escort_mode && ai.dist_our > BASE_RADIUS + 50) {
                escort_time = ai.dist_our / (MAX_VELOCITY * 0.6);
            }

            double total = std::max(approach + pticks + escort_time * 0.3, 1.0);
            double score = ai.points / total;

            // ── Modifiers ───────────────────────────────────────────
            if (ai.baseward > 3.0)
                score *= 1.0 + std::min(ai.baseward / MAX_VELOCITY, 1.0) * 0.5;

            if (ai.opp_pushing)
                score *= 2.0;

            double our_d = dist(si.pos, ai.pos);
            for (auto& os : opp_ships) {
                double od = dist(os.pos, ai.pos);
                if (od < our_d * 0.5 && !ai.opp_pushing) {
                    score *= 0.4;
                    break;
                }
            }

            if (ai.dist_our < ai.dist_opp)
                score *= 1.15;

            // Anti-disruptor scoring
            if (escort_mode) {
                Vec2 ast_to_base = our_base - ai.pos;
                double path_len = ast_to_base.length();
                if (path_len > 1.0) {
                    Vec2 abn = ast_to_base.normalized();
                    double proj = dot(enemy_disruptor_pos - ai.pos, abn);
                    if (proj > 0 && proj < path_len) {
                        Vec2 closest = ai.pos + abn * proj;
                        double perp_d = dist(closest, enemy_disruptor_pos);
                        if (perp_d < 80.0) {
                            score *= 0.6;
                        }
                    }
                }
                double base_to_dis = dist(our_base, enemy_disruptor_pos);
                if (ai.dist_our < base_to_dis * 0.5) {
                    score *= 1.4;
                }
            }

            // Aggressive contest
            for (auto& os : opp_ships) {
                bool opp_in_our_half = dist(os.pos, our_base) < dist(os.pos, opp_base);
                if (!opp_in_our_half) continue;
                double od = dist(os.pos, ai.pos);
                if (od < 200.0 && od > our_d * 0.3) {
                    score *= 1.5;
                    break;
                }
            }

            cands.push_back({si.id, ai.id, score});
        }
    }

    // Sort descending by score
    std::sort(cands.begin(), cands.end(),
              [](const Candidate& a, const Candidate& b) { return a.score > b.score; });

    std::unordered_set<int> used_ships, used_asts;
    std::unordered_map<int, int> assignment;

    for (auto& c : cands) {
        if (used_ships.count(c.sid) || used_asts.count(c.aid)) continue;
        assignment[c.sid] = c.aid;
        used_ships.insert(c.sid);
        used_asts.insert(c.aid);
    }

    // ── Execute per-ship ────────────────────────────────────────────
    json commands = json::array();

    for (auto& si : our_ships) {
        State& state = g_state.ship_states[si.id];

        // If pushing but target changed, reset
        if (state == State::PUSHING) {
            bool target_gone = !assignment.count(si.id);
            bool target_changed = !target_gone && g_state.ship_targets.count(si.id)
                                  && assignment[si.id] != g_state.ship_targets[si.id];
            if (target_gone || target_changed)
                state = State::SEEKING;
        }

        if (assignment.count(si.id))
            g_state.ship_targets[si.id] = assignment[si.id];

        Vec2 acc = {0, 0};
        bool push_flag = false;

        bool in_opp_territory = dist(si.pos, opp_base) < dist(si.pos, our_base);

        if (assignment.count(si.id) && ast_idx.count(assignment[si.id])) {
            auto& ai = asts[ast_idx[assignment[si.id]]];
            double prange = push_range_cc(ai.size);
            double pdist  = push_dist_cc(ai.size);

            Vec2 push_dir = compute_push_dir(ai.pos, our_base, enemy_disruptor_pos, escort_mode);
            Vec2 behind   = push_dir * -1.0;
            bool inside   = in_push_zone(si.pos, ai.pos, behind, prange);

            if (state == State::SEEKING) {
                if (inside) {
                    state = State::PUSHING;
                } else {
                    double nav_range = pdist + 15.0;
                    Vec2 naive_pt = nearest_push_zone_point(si.pos, ai.pos, behind, nav_range);
                    double eta = dist(si.pos, naive_pt) / (MAX_VELOCITY * 0.8);
                    Vec2 future_pos = ai.pos + ai.vel * std::min(eta, 20.0);
                    Vec2 fb = compute_push_dir(future_pos, our_base,
                                               enemy_disruptor_pos, escort_mode) * -1.0;

                    Vec2 target = nearest_push_zone_point(si.pos, future_pos, fb, nav_range);
                    acc = navigate(si.pos, target, ai.pos,
                                   SHIP_RADIUS + ast_radius(ai.size) + 5.0);

                    // Opportunistic push in opponent territory
                    if (in_opp_territory) push_flag = true;
                }
            }

            if (state == State::PUSHING) {
                bool released;

                if (escort_mode) {
                    bool close_enough = ai.dist_our < RELEASE_DIST_ESCORT;
                    bool on_target = will_score_at(ai.pos, ai.vel, our_base, RELEASE_FWD_ESCORT, 0.60);
                    bool past_disruptor = ai.dist_our < dist(enemy_disruptor_pos, our_base) * 0.5;

                    released = !inside
                            || ai.dist_our < BASE_RADIUS
                            || (on_target && (close_enough || past_disruptor));
                } else {
                    released = !inside
                            || ai.dist_our < BASE_RADIUS
                            || will_score_at(ai.pos, ai.vel, our_base, RELEASE_FWD_NORMAL);
                }

                if (released) {
                    state = State::SEEKING;
                } else {
                    Vec2 behind_dir = push_dir * -1.0;
                    Vec2 perp = {-push_dir.y, push_dir.x};
                    double lat_vel = dot(ai.vel, perp);
                    double steer = lat_vel * 0.3;
                    double max_offset = pdist * std::sin(PUSH_ANGLE) * 0.8;
                    steer = std::max(-max_offset, std::min(max_offset, steer));

                    Vec2 ideal = ai.pos + behind_dir * pdist + perp * steer;
                    acc = (ideal - si.pos).normalized(MAX_ACCEL);
                    push_flag = true;
                }
            }
        } else {
            Vec2 center = {width / 2.0, height / 2.0};
            if (dist(si.pos, center) > 50.0)
                acc = (center - si.pos).normalized(MAX_ACCEL * 0.5);
            state = State::SEEKING;
        }

        commands.push_back({
            {"ship_id",      si.id},
            {"acceleration", {{"x", acc.x}, {"y", acc.y}}},
            {"push",         push_flag},
        });
    }

    g_output = json{{"commands", commands}}.dump();
    return g_output.c_str();
}

void s5_reset() {
    g_state.ship_states.clear();
    g_state.ship_targets.clear();
    g_state.disruptor_ticks_seen = 0;
}

} // extern "C"

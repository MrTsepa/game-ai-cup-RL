// Shared library wrapper for strategy_1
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
static constexpr double PUSH_RANGE_EDGE = 50.0;
static constexpr double BASE_RADIUS     = 100.0;
static constexpr double SHIP_RADIUS     = 15.0;
static constexpr double PUSH_ANGLE      = M_PI / 4.0;

static double ast_radius(const std::string& size) {
    if (size == "large")  return 20.0;
    if (size == "medium") return 10.0;
    return 5.0;
}

static double push_range_cc(const std::string& size) {
    return PUSH_RANGE_EDGE + SHIP_RADIUS + ast_radius(size);
}

struct Vec2 {
    double x = 0, y = 0;
    double length() const { return std::sqrt(x * x + y * y); }
    Vec2 normalized(double mag = 1.0) const {
        double len = length();
        if (len < 1e-9) return {0, 0};
        return {x / len * mag, y / len * mag};
    }
};

Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
Vec2 operator*(Vec2 a, double s) { return {a.x * s, a.y * s}; }

double dot  (Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
double cross(Vec2 a, Vec2 b) { return a.x * b.y - a.y * b.x; }
double dist (Vec2 a, Vec2 b) { return (a - b).length(); }

Vec2 rotate(Vec2 v, double angle) {
    double c = std::cos(angle), s = std::sin(angle);
    return {v.x * c - v.y * s, v.x * s + v.y * c};
}

Vec2 nearest_push_zone_point(Vec2 pos, Vec2 apos, Vec2 behind, double push_range) {
    Vec2   from_ast_norm = (pos - apos).normalized();
    double cos_a  = dot(behind, from_ast_norm);
    double sin_a  = cross(behind, from_ast_norm);
    double angle  = std::atan2(sin_a, cos_a);
    double clamped = std::max(-PUSH_ANGLE, std::min(PUSH_ANGLE, angle));
    return apos + (rotate(behind, clamped) * push_range);
}

bool in_push_zone(Vec2 pos, Vec2 apos, Vec2 behind, double push_range) {
    Vec2 from_ast = (pos - apos);
    if (from_ast.length() > push_range) return false;
    double angle = std::atan2(cross(behind, from_ast.normalized()),
                              dot(behind, from_ast.normalized()));
    return std::abs(angle) <= PUSH_ANGLE;
}

Vec2 navigate(Vec2 pos, Vec2 target, Vec2 obs_center, double obs_radius) {
    Vec2   to_target      = target - pos;
    double to_target_len  = to_target.length();
    Vec2   to_target_norm = to_target.normalized();
    double raw  = dot(obs_center - pos, to_target_norm);
    double proj = raw < 0.0 ? 0.0 : (raw > to_target_len ? to_target_len : raw);
    Vec2   closest = pos + (to_target_norm * proj);
    if (dist(closest, obs_center) < obs_radius) {
        Vec2 perp1 = {-to_target_norm.y,  to_target_norm.x};
        Vec2 perp2 = { to_target_norm.y, -to_target_norm.x};
        Vec2 obs_to_ship = (pos - obs_center).normalized();
        Vec2 perp = (dot(obs_to_ship, perp1) >= 0) ? perp1 : perp2;
        return (obs_center + (perp * (obs_radius + 5.0)) - pos).normalized(MAX_ACCEL);
    }
    return to_target.normalized(MAX_ACCEL);
}

static int asteroid_points(const json& ast) {
    std::string sz = ast["size"].get<std::string>();
    if (sz == "large")  return 20;
    if (sz == "medium") return 10;
    return 5;
}

enum class State { SEEKING, PUSHING };

// ── Persistent state across ticks ───────────────────────────────────────────
struct S1State {
    bool initialized = false;
    int player_index;
    double width, height;
    Vec2 base;
    Vec2 corners[4];
    std::unordered_map<int, State> ship_states;
    std::unordered_map<int, int> ship_targets;
};

static S1State g_state;

static bool near_corner(Vec2 p) {
    for (int i = 0; i < 4; i++)
        if (dist(p, g_state.corners[i]) < 50.0) return true;
    return false;
}

// Output buffer
static std::string g_output;

extern "C" {

void s1_init(const char* init_json) {
    auto init = json::parse(init_json);
    g_state.player_index = init["player_index"].get<int>();
    g_state.width  = init["width"].get<double>();
    g_state.height = init["height"].get<double>();
    g_state.base = {g_state.player_index == 0 ? 0.0 : g_state.width, g_state.height / 2.0};
    g_state.corners[0] = {0, 0};
    g_state.corners[1] = {g_state.width, 0};
    g_state.corners[2] = {0, g_state.height};
    g_state.corners[3] = {g_state.width, g_state.height};
    g_state.ship_states.clear();
    g_state.ship_targets.clear();
    g_state.initialized = true;
}

const char* s1_get_action(const char* state_json) {
    auto gs = json::parse(state_json);
    auto& base = g_state.base;

    auto& ships     = gs["player"]["ships"];
    auto& asteroids = gs["asteroids"];

    // Build set of valid asteroid ids and their data
    std::unordered_map<int, const json*> ast_by_id;
    for (auto& ast : asteroids) {
        Vec2 apos = {ast["position"]["x"].get<double>(),
                     ast["position"]["y"].get<double>()};
        if (!near_corner(apos))
            ast_by_id[ast["id"].get<int>()] = &ast;
    }

    // Collect ship ids sorted ascending
    std::vector<int> ship_ids;
    for (auto& ship : ships) ship_ids.push_back(ship["id"].get<int>());
    std::sort(ship_ids.begin(), ship_ids.end());

    // Build a quick lookup: ship_id -> ship json
    std::unordered_map<int, const json*> ship_by_id;
    for (auto& ship : ships) ship_by_id[ship["id"].get<int>()] = &ship;

    // Greedy assignment: ships in id order each claim the best available asteroid.
    // PUSHING ships keep their current target if it still exists.
    std::unordered_set<int> claimed;
    std::unordered_map<int, int> assignment;

    for (int sid : ship_ids) {
        if (g_state.ship_states.find(sid) == g_state.ship_states.end())
            g_state.ship_states[sid] = State::SEEKING;

        // PUSHING: try to keep current target
        if (g_state.ship_states[sid] == State::PUSHING && g_state.ship_targets.count(sid)) {
            int tid = g_state.ship_targets[sid];
            if (ast_by_id.count(tid) && !claimed.count(tid)) {
                assignment[sid] = tid;
                claimed.insert(tid);
                continue;
            }
            // Target gone or stolen -- fall through to re-assign
            g_state.ship_states[sid] = State::SEEKING;
        }

        // SEEKING: score all unclaimed asteroids, pick best
        Vec2 pos = {(*ship_by_id[sid])["position"]["x"].get<double>(),
                    (*ship_by_id[sid])["position"]["y"].get<double>()};

        double best_score = -1.0;
        int    best_id    = -1;
        for (auto& [aid, ast_ptr] : ast_by_id) {
            if (claimed.count(aid)) continue;
            Vec2   apos  = {(*ast_ptr)["position"]["x"].get<double>(),
                            (*ast_ptr)["position"]["y"].get<double>()};
            int    pts   = asteroid_points(*ast_ptr);
            double time_est = dist(pos, apos) + dist(apos, base);
            double score = pts / time_est;
            if (score > best_score) { best_score = score; best_id = aid; }
        }

        if (best_id >= 0) {
            assignment[sid] = best_id;
            g_state.ship_targets[sid] = best_id;
            claimed.insert(best_id);
        }
    }

    // Execute per-ship logic using assigned asteroid
    json commands = json::array();

    for (auto& ship : ships) {
        int  sid = ship["id"].get<int>();
        Vec2 pos = {ship["position"]["x"].get<double>(),
                    ship["position"]["y"].get<double>()};

        State& state = g_state.ship_states[sid];
        Vec2   acc   = {0, 0};
        bool   push  = false;

        if (assignment.count(sid)) {
            const json& ast  = *ast_by_id[assignment[sid]];
            Vec2 apos        = {ast["position"]["x"].get<double>(),
                                ast["position"]["y"].get<double>()};
            std::string ast_size = ast["size"].get<std::string>();
            double prange    = push_range_cc(ast_size);
            Vec2 to_base     = (base - apos).normalized();
            Vec2 behind      = to_base * -1.0;
            bool inside_zone = in_push_zone(pos, apos, behind, prange);
            double ast_to_base_d = dist(apos, base);

            if (state == State::SEEKING) {
                if (inside_zone) {
                    state = State::PUSHING;
                } else {
                    Vec2 target = nearest_push_zone_point(pos, apos, behind, prange);
                    acc = navigate(pos, target, apos, SHIP_RADIUS + 20.0);
                }
            }

            if (state == State::PUSHING) {
                if (!inside_zone || ast_to_base_d < BASE_RADIUS) {
                    state = State::SEEKING;
                } else {
                    Vec2 ideal = apos + (behind * (prange * 0.8));
                    acc  = (ideal - pos).normalized(MAX_ACCEL);
                    push = true;
                }
            }
        }

        commands.push_back({
            {"ship_id",      sid},
            {"acceleration", {{"x", acc.x}, {"y", acc.y}}},
            {"push",         push},
        });
    }

    g_output = json{{"commands", commands}}.dump();
    return g_output.c_str();
}

void s1_reset() {
    g_state.ship_states.clear();
    g_state.ship_targets.clear();
}

} // extern "C"

// Shared library wrapper for strategy_18 (Collision-aware MPC)
// Strips stdin/stdout I/O, exposes get_action() via extern "C"

#include <cmath>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <string>
#include <cstring>
#include <chrono>
#include <random>
#include "json.hpp"

using json = nlohmann::json;

// ── Game constants ──────────────────────────────────────────────────────────
static constexpr double MAX_ACCEL=5, MAX_VELOCITY=15, PUSH_RANGE_EDGE=50;
static constexpr double BASE_RADIUS=100, SHIP_RADIUS=15, PUSH_ANGLE=M_PI/4;
static constexpr double PUSH_FORCE_MAX=2000, DT=0.1, SHIP_MASS=10;
static constexpr double PUSH_EDGE_DIST=5, RESTITUTION=0.5;
static constexpr double OUR_PUSH_FORCE=PUSH_FORCE_MAX*(1-PUSH_EDGE_DIST/PUSH_RANGE_EDGE);
static constexpr double RELEASE_FWD_NORMAL=14.0, RELEASE_FWD_ESCORT=14.5, RELEASE_DIST_ESCORT=250;

static constexpr double CAMPER_HOME_DIST=110;
static constexpr double CAMPER_SCAN_RANGE=500;

// MPC settings
static constexpr int    MPC_FIXED_STEPS = 4;
static constexpr int    MPC_HORIZON     = 25;
static constexpr int    MPC_MAX_FIXED   = 25;
static constexpr long long MPC_BUDGET_NS = 10000000LL; // 10ms per ship
static constexpr long long CAMPER_MPC_BUDGET_NS = 15000000LL; // 15ms for camper

// CEM settings
static constexpr int CEM_TOP_K = 8;
static constexpr double CEM_SIGMAS[] = {0.5, 0.3, 0.18};
static constexpr int CEM_N_ROUNDS = 3;

static double ast_radius(const std::string&sz){return sz=="large"?20:sz=="medium"?10:5;}
static double ast_mass(const std::string&sz){return sz=="large"?30:sz=="medium"?20:15;}
static int ast_points(const std::string&sz){return sz=="large"?20:sz=="medium"?10:5;}

struct Vec2{double x=0,y=0;
    double length()const{return std::sqrt(x*x+y*y);}
    Vec2 normalized(double m=1)const{double l=length();return l<1e-9?Vec2{0,0}:Vec2{x/l*m,y/l*m};}};
Vec2 operator-(Vec2 a,Vec2 b){return{a.x-b.x,a.y-b.y};}
Vec2 operator+(Vec2 a,Vec2 b){return{a.x+b.x,a.y+b.y};}
Vec2 operator*(Vec2 a,double s){return{a.x*s,a.y*s};}
double dot(Vec2 a,Vec2 b){return a.x*b.x+a.y*b.y;}
double cross(Vec2 a,Vec2 b){return a.x*b.y-a.y*b.x;}
double dist(Vec2 a,Vec2 b){return(a-b).length();}
Vec2 rotate(Vec2 v,double a){double c=cos(a),s=sin(a);return{v.x*c-v.y*s,v.x*s+v.y*c};}

static double push_range_cc(const std::string&sz){return PUSH_RANGE_EDGE+SHIP_RADIUS+ast_radius(sz);}
static double push_dist_cc(const std::string&sz){return SHIP_RADIUS+ast_radius(sz)+PUSH_EDGE_DIST;}

Vec2 nearest_push_zone_point(Vec2 pos,Vec2 apos,Vec2 behind,double prange){
    Vec2 fa=(pos-apos).normalized();double ang=atan2(cross(behind,fa),dot(behind,fa));
    return apos+rotate(behind,std::max(-PUSH_ANGLE,std::min(PUSH_ANGLE,ang)))*prange;}
bool in_push_zone(Vec2 pos,Vec2 apos,Vec2 behind,double prange){
    Vec2 d=pos-apos;if(d.length()>prange)return false;
    return std::abs(atan2(cross(behind,d.normalized()),dot(behind,d.normalized())))<=PUSH_ANGLE;}
Vec2 navigate(Vec2 pos,Vec2 target,Vec2 obs,double obs_r){
    Vec2 tt=target-pos;double tl=tt.length();Vec2 tn=tt.normalized();
    double proj=std::max(0.0,std::min(tl,dot(obs-pos,tn)));
    if(dist(pos+tn*proj,obs)<obs_r){Vec2 p1={-tn.y,tn.x},p2={tn.y,-tn.x},aw=(pos-obs).normalized();
        return(obs+(dot(aw,p1)>=0?p1:p2)*(obs_r+5)-pos).normalized(MAX_ACCEL);}
    return tt.normalized(MAX_ACCEL);}
bool will_score_at(Vec2 ap,Vec2 av,Vec2 base,double ft,double dr=0.70){
    Vec2 tb=(base-ap).normalized();double fwd=dot(av,tb);
    if(fwd<ft||fwd<1)return false;
    return std::abs(dot(av,Vec2{-tb.y,tb.x}))*(dist(ap,base)/fwd)<BASE_RADIUS*dr;}
double estimate_push_ticks(const std::string&sz,double bw){
    double a=OUR_PUSH_FORCE*DT/ast_mass(sz);return(14.5-bw)<=0?0:std::ceil((14.5-bw)/a);}
Vec2 compute_push_dir(Vec2 ap,Vec2 ob,Vec2 dp,bool da){
    Vec2 tb=(ob-ap).normalized();if(!da)return tb;
    Vec2 ab=ob-ap;double pl=ab.length();if(pl<1)return tb;
    Vec2 abn=ab.normalized();double pr=dot(dp-ap,abn);
    if(pr<=0||pr>=pl)return tb;double pd=dist(ap+abn*pr,dp);
    if(pd<120){Vec2 pp={-abn.y,abn.x};double si=dot(dp-ap,pp);
        return rotate(tb,(si>0?-1:1)*(120-pd)/120*0.45);}return tb;}

struct AstInfo{int id;Vec2 pos,vel;std::string size;int points;
    double dist_our,dist_opp,baseward,opp_baseward;
    bool scoring_ours,scoring_theirs,opp_pushing,corner;};
struct ShipInfo{int id;Vec2 pos,vel;};
enum class State{SEEKING,PUSHING};

// Anti-camper state (set per-tick before MPC calls)
static Vec2 g_camper_pos = {-999, -999};
static bool g_anticamper = false;

// Compute push target that routes around the enemy camper
static inline Vec2 anticamper_target(Vec2 ap, Vec2 our_base) {
    if (!g_anticamper) return our_base;
    Vec2 to_b = (our_base - ap).normalized();
    double d_base = dist(ap, our_base);
    double proj = dot(g_camper_pos - ap, to_b);
    if (proj <= 0 || proj >= d_base) return our_base;
    Vec2 on_line = ap + to_b * proj;
    double off_d = dist(g_camper_pos, on_line);
    if (off_d >= 200) return our_base;
    Vec2 perp = {-to_b.y, to_b.x};
    double side = dot(g_camper_pos - ap, perp) > 0 ? -1.0 : 1.0;
    double disp = std::min((200 - off_d) * 1.5, 300.0);
    return {our_base.x + perp.x * disp * side, our_base.y + perp.y * disp * side};
}

// ============================================================
// SIMULATION-BASED MPC
// ============================================================

static constexpr double SIM_WIDTH=1280, SIM_HEIGHT=800;

static inline void wall_bounce(Vec2& pos, Vec2& vel, double radius) {
    if(pos.x<radius){ pos.x=radius+(radius-pos.x)*RESTITUTION; vel.x=std::fabs(vel.x)*RESTITUTION; }
    if(pos.x>SIM_WIDTH-radius){ double o=pos.x-(SIM_WIDTH-radius); pos.x=(SIM_WIDTH-radius)-o*RESTITUTION; vel.x=-std::fabs(vel.x)*RESTITUTION; }
    if(pos.y<radius){ pos.y=radius+(radius-pos.y)*RESTITUTION; vel.y=std::fabs(vel.y)*RESTITUTION; }
    if(pos.y>SIM_HEIGHT-radius){ double o=pos.y-(SIM_HEIGHT-radius); pos.y=(SIM_HEIGHT-radius)-o*RESTITUTION; vel.y=-std::fabs(vel.y)*RESTITUTION; }
}

static inline void resolve_body_pair(Vec2& p1, Vec2& v1, double r1, double m1,
                                      Vec2& p2, Vec2& v2, double r2, double m2){
    double dx=p2.x-p1.x, dy=p2.y-p1.y;
    double d2=dx*dx+dy*dy;
    double min_d=r1+r2;
    if(d2>=min_d*min_d || d2<0.0001) return;
    double d=std::sqrt(d2);
    double overlap=min_d-d;
    double nx=dx/d, ny=dy/d;
    double inv_total=1.0/(m1+m2);
    p1.x-=nx*overlap*m2*inv_total; p1.y-=ny*overlap*m2*inv_total;
    p2.x+=nx*overlap*m1*inv_total; p2.y+=ny*overlap*m1*inv_total;
    double rv=(v1.x-v2.x)*nx+(v1.y-v2.y)*ny;
    if(rv>0){
        double j=-(1+RESTITUTION)*rv*inv_total;
        v1.x+=j*m2*nx; v1.y+=j*m2*ny;
        v2.x-=j*m1*nx; v2.y-=j*m1*ny;
    }
}

static inline void swept_collide(Vec2& p1, Vec2& v1, double r1, double m1,
                                  Vec2& p2, Vec2& v2, double r2, double m2){
    double min_d=r1+r2;
    Vec2 d0={p1.x-p2.x, p1.y-p2.y};
    Vec2 dv={v1.x-v2.x, v1.y-v2.y};
    double qa=dv.x*dv.x+dv.y*dv.y;
    double qb=2*(d0.x*dv.x+d0.y*dv.y);
    double qc=d0.x*d0.x+d0.y*d0.y-min_d*min_d;
    double disc=qb*qb-4*qa*qc;
    if(disc<0 || qa<1e-9) return;
    double sq=std::sqrt(disc);
    double t_hit=(-qb-sq)/(2*qa);
    if(t_hit<0 || t_hit>1.0) return;
    p1.x+=v1.x*t_hit; p1.y+=v1.y*t_hit;
    p2.x+=v2.x*t_hit; p2.y+=v2.y*t_hit;
    double cdx=p2.x-p1.x, cdy=p2.y-p1.y;
    double cd=std::sqrt(cdx*cdx+cdy*cdy);
    if(cd>0.001){
        double cnx=cdx/cd, cny=cdy/cd;
        double inv_total=1.0/(m1+m2);
        double rv=(v1.x-v2.x)*cnx+(v1.y-v2.y)*cny;
        if(rv>0){
            double j=-(1+RESTITUTION)*rv*inv_total;
            v1.x+=j*m2*cnx; v1.y+=j*m2*cny;
            v2.x-=j*m1*cnx; v2.y-=j*m1*cny;
        }
    }
    double rem=1.0-t_hit;
    p1.x+=v1.x*rem; p1.y+=v1.y*rem;
    p2.x+=v2.x*rem; p2.y+=v2.y*rem;
}

struct Obstacle { Vec2 pos, vel; double radius, mass; };
static constexpr int MAX_OBSTACLES = 8;

static inline void sim_tick(Vec2& sp, Vec2& sv, Vec2 acc, bool push_on,
                             Vec2& ap, Vec2& av, double ast_r, double ast_m,
                             Obstacle* obstacles=nullptr, int n_obstacles=0){
    double al=acc.length();
    if(al>MAX_ACCEL){ acc.x*=MAX_ACCEL/al; acc.y*=MAX_ACCEL/al; }
    if(push_on){
        double dx=ap.x-sp.x, dy=ap.y-sp.y;
        double d=std::sqrt(dx*dx+dy*dy);
        double edge=d-SHIP_RADIUS-ast_r;
        if(edge>=0.0 && edge<PUSH_RANGE_EDGE){
            double force=PUSH_FORCE_MAX*(1.0-edge/PUSH_RANGE_EDGE);
            double inv_d=1.0/d;
            double dv=force*DT/ast_m;
            av.x+=dx*inv_d*dv;
            av.y+=dy*inv_d*dv;
        }
    }
    sv.x+=acc.x; sv.y+=acc.y;
    static constexpr double B2_MAX_TRANS=20.0;
    double svl=sv.length();
    if(svl>B2_MAX_TRANS){ sv.x*=B2_MAX_TRANS/svl; sv.y*=B2_MAX_TRANS/svl; }
    double avl0=av.length();
    if(avl0>B2_MAX_TRANS){ av.x*=B2_MAX_TRANS/avl0; av.y*=B2_MAX_TRANS/avl0; }
    double min_d=SHIP_RADIUS+ast_r;
    Vec2 d0={sp.x-ap.x, sp.y-ap.y};
    Vec2 dv={sv.x-av.x, sv.y-av.y};
    double qa=dv.x*dv.x+dv.y*dv.y;
    double qb=2*(d0.x*dv.x+d0.y*dv.y);
    double qc=d0.x*d0.x+d0.y*d0.y-min_d*min_d;
    double disc=qb*qb-4*qa*qc;
    if(disc>=0 && qa>1e-9){
        double sq=std::sqrt(disc);
        double t_hit=(-qb-sq)/(2*qa);
        if(t_hit>=0 && t_hit<=1.0){
            sp.x+=sv.x*t_hit; sp.y+=sv.y*t_hit;
            ap.x+=av.x*t_hit; ap.y+=av.y*t_hit;
            double cdx=ap.x-sp.x, cdy=ap.y-sp.y;
            double cd=std::sqrt(cdx*cdx+cdy*cdy);
            if(cd>0.001){
                double cnx=cdx/cd, cny=cdy/cd;
                double inv_total=1.0/(SHIP_MASS+ast_m);
                double rv=(sv.x-av.x)*cnx+(sv.y-av.y)*cny;
                if(rv>0){
                    double j=-(1+RESTITUTION)*rv*inv_total;
                    sv.x+=j*ast_m*cnx; sv.y+=j*ast_m*cny;
                    av.x-=j*SHIP_MASS*cnx; av.y-=j*SHIP_MASS*cny;
                }
            }
            double rem=1.0-t_hit;
            sp.x+=sv.x*rem; sp.y+=sv.y*rem;
            ap.x+=av.x*rem; ap.y+=av.y*rem;
        } else {
            sp.x+=sv.x; sp.y+=sv.y;
            ap.x+=av.x; ap.y+=av.y;
        }
    } else {
        sp.x+=sv.x; sp.y+=sv.y;
        ap.x+=av.x; ap.y+=av.y;
    }
    resolve_body_pair(sp, sv, SHIP_RADIUS, SHIP_MASS, ap, av, ast_r, ast_m);
    for(int i=0;i<n_obstacles;i++){
        obstacles[i].pos.x+=obstacles[i].vel.x;
        obstacles[i].pos.y+=obstacles[i].vel.y;
        wall_bounce(obstacles[i].pos, obstacles[i].vel, obstacles[i].radius);
        resolve_body_pair(ap, av, ast_r, ast_m, obstacles[i].pos, obstacles[i].vel, obstacles[i].radius, obstacles[i].mass);
        resolve_body_pair(sp, sv, SHIP_RADIUS, SHIP_MASS, obstacles[i].pos, obstacles[i].vel, obstacles[i].radius, obstacles[i].mass);
    }
    double vl=sv.length();
    if(vl>MAX_VELOCITY){ sv.x*=MAX_VELOCITY/vl; sv.y*=MAX_VELOCITY/vl; }
    double avl=av.length();
    if(avl>MAX_VELOCITY){ av.x*=MAX_VELOCITY/avl; av.y*=MAX_VELOCITY/avl; }
    wall_bounce(sp, sv, SHIP_RADIUS);
    wall_bounce(ap, av, ast_r);
}

static inline Vec2 mpc_greedy_acc(Vec2 sp, Vec2 sv, Vec2 ap, Vec2 av_ast, Vec2 our_base, double pdi, double ast_r, bool& push_out){
    Vec2 push_dir=(our_base-ap).normalized();
    Vec2 behind=push_dir*-1;
    double prg=PUSH_RANGE_EDGE+SHIP_RADIUS+ast_r;
    bool in_pz=in_push_zone(sp,ap,behind,prg);
    if(in_pz){
        push_out=true;
        Vec2 perp={-push_dir.y, push_dir.x};
        double lat=dot(av_ast, perp)*0.3;
        double mx=pdi*std::sin(PUSH_ANGLE)*0.8;
        lat=std::max(-mx, std::min(mx, lat));
        Vec2 target_pos=ap+behind*pdi+perp*lat;
        Vec2 pos_err=target_pos-sp;
        Vec2 vel_err={av_ast.x-sv.x, av_ast.y-sv.y};
        Vec2 combined={pos_err.x*0.5 + vel_err.x*0.5, pos_err.y*0.5 + vel_err.y*0.5};
        return combined.normalized(MAX_ACCEL);
    } else {
        push_out=false;
        double nr=pdi+15;
        Vec2 target=nearest_push_zone_point(sp,ap,behind,nr);
        return navigate(sp,target,ap,SHIP_RADIUS+ast_r+15);
    }
}

enum class PushPolicy {
    ZONE, ALIGNED, AWAY_OPP, ALWAYS, NEVER
};

static inline bool should_push(Vec2 sp, Vec2 ap, Vec2 our_base,
                                double ast_r, PushPolicy policy){
    double dx=ap.x-sp.x, dy=ap.y-sp.y;
    double d=std::sqrt(dx*dx+dy*dy);
    double edge=d-SHIP_RADIUS-ast_r;
    if(edge<0.0 || edge>=PUSH_RANGE_EDGE) return false;
    switch(policy){
        case PushPolicy::NEVER: return false;
        case PushPolicy::ALWAYS: return true;
        case PushPolicy::ALIGNED: {
            Vec2 push_dir={dx/d, dy/d};
            Vec2 to_base=(our_base-ap).normalized();
            return dot(push_dir, to_base) > 0.0;
        }
        case PushPolicy::AWAY_OPP: {
            Vec2 push_dir={dx/d, dy/d};
            Vec2 away_from_base=(ap-our_base).normalized();
            return dot(push_dir, away_from_base) > 0.0;
        }
        case PushPolicy::ZONE: {
            Vec2 behind=(ap-our_base).normalized();
            double prg=PUSH_RANGE_EDGE+SHIP_RADIUS+ast_r;
            return in_push_zone(sp,ap,behind,prg);
        }
    }
    return false;
}

// ============================================================
// ENEMY SIMULATION (inline, per-evaluation)
// ============================================================

struct EnemySim { Vec2 pos, vel; };
static constexpr int MAX_ENEMIES = 3;

static inline void advance_enemy(EnemySim& e, Vec2& ap, Vec2& av, Vec2 enemy_base,
                                  double pdi, double ast_r, double ast_m=20.0){
    Vec2 to_ast=(ap-e.pos);
    double d=to_ast.length();
    Vec2 direct=(d>0.01)?to_ast.normalized(MAX_ACCEL):Vec2{0,0};
    Vec2 push_dir=(enemy_base-ap).normalized();
    Vec2 pushpos=ap+push_dir*(-pdi);
    Vec2 to_pp=(pushpos-e.pos);
    double ppd=to_pp.length();
    Vec2 pp_dir=(ppd>0.01)?to_pp.normalized(MAX_ACCEL):Vec2{0,0};
    Vec2 eacc={direct.x*0.65+pp_dir.x*0.35, direct.y*0.65+pp_dir.y*0.35};
    double al=eacc.length();
    if(al>MAX_ACCEL){ eacc.x*=MAX_ACCEL/al; eacc.y*=MAX_ACCEL/al; }
    e.vel.x+=eacc.x; e.vel.y+=eacc.y;
    static constexpr double B2_MAX_TRANS=20.0;
    double evl=e.vel.length();
    if(evl>B2_MAX_TRANS){ e.vel.x*=B2_MAX_TRANS/evl; e.vel.y*=B2_MAX_TRANS/evl; }
    swept_collide(e.pos, e.vel, SHIP_RADIUS, SHIP_MASS, ap, av, ast_r, ast_m);
    resolve_body_pair(e.pos, e.vel, SHIP_RADIUS, SHIP_MASS, ap, av, ast_r, ast_m);
    double evl2=e.vel.length();
    if(evl2>MAX_VELOCITY){ e.vel.x*=MAX_VELOCITY/evl2; e.vel.y*=MAX_VELOCITY/evl2; }
    double avl2=av.length();
    if(avl2>MAX_VELOCITY){ av.x*=MAX_VELOCITY/avl2; av.y*=MAX_VELOCITY/avl2; }
    wall_bounce(e.pos, e.vel, SHIP_RADIUS);
}

static constexpr double ENEMY_PUSH_ANGLE = M_PI/2;
static inline void apply_enemy_push(const EnemySim& e, Vec2& ap, Vec2& av,
                                     double ast_r, double ast_m, Vec2 enemy_base,
                                     Vec2 our_base={0,0}){
    double dx=ap.x-e.pos.x, dy=ap.y-e.pos.y;
    double d=std::sqrt(dx*dx+dy*dy);
    double edge=d-SHIP_RADIUS-ast_r;
    if(edge<0.0 || edge>=PUSH_RANGE_EDGE) return;
    double prg=PUSH_RANGE_EDGE+SHIP_RADIUS+ast_r;
    if(d>prg) return;
    bool camper_mode = (dist(e.pos, our_base) < 400);
    bool should_push = false;
    if(camper_mode){
        double ast_dist_our = dist(ap, our_base);
        double enemy_dist_our = dist(e.pos, our_base);
        should_push = (ast_dist_our >= enemy_dist_our);
    } else {
        Vec2 behind=(enemy_base-ap).normalized()*-1;
        Vec2 rel=(e.pos-ap).normalized();
        double angle=std::abs(std::atan2(cross(behind,rel), dot(behind,rel)));
        should_push = (angle <= ENEMY_PUSH_ANGLE);
    }
    if(!should_push) return;
    double force=PUSH_FORCE_MAX*(1.0-edge/PUSH_RANGE_EDGE);
    double inv_d=1.0/d;
    double dv=force*DT/ast_m;
    av.x+=dx*inv_d*dv;
    av.y+=dy*inv_d*dv;
}

// ============================================================
// UNIFIED EVALUATION: Collector (lower = better, returns ETA)
// ============================================================

static double mpc_eval_collector(
        Vec2 sp, Vec2 sv, Vec2 ap, Vec2 av,
        double ast_r, double ast_m, Vec2 our_base,
        const Vec2 fixed_accs[], int n_fixed,
        PushPolicy policy,
        const EnemySim* enemies_init, int n_enemies, Vec2 enemy_base,
        int first_push_override = -1,
        const Obstacle* obstacles_init=nullptr, int n_obstacles=0)
{
    double bx=our_base.x, by=our_base.y;
    double br2=BASE_RADIUS*BASE_RADIUS;
    double pdi=SHIP_RADIUS+ast_r+PUSH_EDGE_DIST;

    EnemySim enemies[MAX_ENEMIES];
    for(int i=0;i<n_enemies;i++) enemies[i]=enemies_init[i];

    Obstacle obs[MAX_OBSTACLES];
    for(int i=0;i<n_obstacles;i++) obs[i]=obstacles_init[i];

    double cum_push_progress=0;
    double prev_dist_base=std::sqrt((ap.x-bx)*(ap.x-bx)+(ap.y-by)*(ap.y-by));

    for(int t=0;t<MPC_HORIZON;t++){
        Vec2 acc; bool dummy;
        if(t<n_fixed){
            acc=fixed_accs[t];
        } else {
            Vec2 push_tgt = anticamper_target(ap, our_base);
            acc=mpc_greedy_acc(sp,sv,ap,av,push_tgt,pdi,ast_r,dummy);
        }

        for(int i=0;i<n_enemies;i++){
            apply_enemy_push(enemies[i], ap, av, ast_r, ast_m, enemy_base, our_base);
            advance_enemy(enemies[i], ap, av, enemy_base, pdi, ast_r, ast_m);
        }

        bool push_on;
        if(t==0 && first_push_override>=0){
            push_on = (first_push_override==1);
        } else {
            push_on = should_push(sp,ap,our_base,ast_r,policy);
        }

        sim_tick(sp,sv,acc,push_on,ap,av,ast_r,ast_m,obs,n_obstacles);

        {
            double cur_d=std::sqrt((ap.x-bx)*(ap.x-bx)+(ap.y-by)*(ap.y-by));
            double step=prev_dist_base-cur_d;
            if(step>0 && push_on && t<n_fixed) cum_push_progress+=step;
            prev_dist_base=cur_d;
        }

        double dx=ap.x-bx, dy=ap.y-by;
        if(dx*dx+dy*dy<br2) return (double)(t+1);

        double edx=ap.x-enemy_base.x, edy=ap.y-enemy_base.y;
        if(edx*edx+edy*edy<br2) return 1000.0;
    }

    double dx=ap.x-bx, dy=ap.y-by;
    double d=std::sqrt(dx*dx+dy*dy);
    double toward=((-dx*av.x)+(-dy*av.y))/std::max(d,1.0);

    double push_time;
    if(toward < -5.0){
        push_time = d * 2.0 / MAX_VELOCITY;
    } else if(toward < 0){
        double push_accel = OUR_PUSH_FORCE * DT / ast_m;
        double decel_ticks = -toward / std::max(push_accel, 0.1);
        push_time = decel_ticks + d / std::max(push_accel * 2.0, 1.0);
    } else if(toward > 0.5 && d > BASE_RADIUS){
        push_time = (d - BASE_RADIUS) / toward;
    } else {
        push_time = d / std::max(toward, 0.5);
    }
    if(toward > 0) push_time -= toward * 0.3;

    Vec2 to_base=(our_base-ap).normalized();
    Vec2 pushpos={ap.x - to_base.x*pdi, ap.y - to_base.y*pdi};
    double sp_d=dist(sp, pushpos);
    Vec2 dtp=(pushpos-sp).normalized();
    double ship_toward_pp=dot(sv,dtp);
    double eff_speed=std::max((ship_toward_pp+MAX_VELOCITY)*0.5, MAX_VELOCITY*0.25);
    double approach_time=sp_d/eff_speed;
    double progress_discount=0;
    if(n_enemies>0 && n_fixed>=3)
        progress_discount=std::min(cum_push_progress * 0.1, 8.0);
    return MPC_HORIZON + approach_time + push_time - progress_discount;
}

// ============================================================
// UNIFIED EVALUATION: Camper (lower = better, prevents opp scoring)
// ============================================================

static double mpc_eval_camper(
        Vec2 sp, Vec2 sv, Vec2 ap, Vec2 av,
        double ast_r, double ast_m, Vec2 our_base,
        Vec2 opp_base,
        const Vec2 fixed_accs[], int n_fixed,
        const EnemySim* enemies_init, int n_enemies, Vec2 enemy_base,
        int ast_pts,
        int first_push_override = -1)
{
    double pdi=SHIP_RADIUS+ast_r+PUSH_EDGE_DIST;

    EnemySim enemies[MAX_ENEMIES];
    for(int i=0;i<n_enemies;i++) enemies[i]=enemies_init[i];

    for(int t=0;t<MPC_HORIZON;t++){
        Vec2 acc; bool dummy;
        if(t<n_fixed){
            acc=fixed_accs[t];
        } else {
            acc=mpc_greedy_acc(sp,sv,ap,av,our_base,pdi,ast_r,dummy);
        }

        for(int i=0;i<n_enemies;i++){
            apply_enemy_push(enemies[i], ap, av, ast_r, ast_m, enemy_base);
            advance_enemy(enemies[i], ap, av, enemy_base, pdi, ast_r, ast_m);
        }

        bool push_on;
        if(t==0 && first_push_override>=0){
            push_on = (first_push_override==1);
        } else {
            push_on = should_push(sp,ap,opp_base,ast_r,PushPolicy::ALWAYS);
        }

        sim_tick(sp,sv,acc,push_on,ap,av,ast_r,ast_m);

        if(dist(ap, opp_base) < BASE_RADIUS) return 10000.0 * ast_pts;
    }

    double dx=ap.x-our_base.x, dy=ap.y-our_base.y;
    double d_our=std::sqrt(dx*dx+dy*dy);
    Vec2 to_our={-dx/std::max(d_our,1.0), -dy/std::max(d_our,1.0)};
    double toward_our=dot(av, to_our);
    double d_opp=dist(ap, opp_base);
    return (-toward_our * 10.0 - d_opp * 0.5) / ast_pts;
}

// ============================================================
// WARM-STARTING: Trajectory cache
// ============================================================

struct CachedTrajectory {
    Vec2 accs[MPC_MAX_FIXED];
    int n_fixed;
    int target_ast_id;
    bool valid = false;
};

static std::unordered_map<int, CachedTrajectory> traj_cache;

// ============================================================
// CEM Elite tracking
// ============================================================

struct Elite {
    double angle;
    int duration;
    double score;
};

static void elite_insert(Elite elites[], int& n_elites, double angle, int duration, double score){
    if(n_elites < CEM_TOP_K){
        elites[n_elites++] = {angle, duration, score};
        int i=n_elites-1;
        while(i>0){
            int p=(i-1)/2;
            if(elites[i].score > elites[p].score){
                std::swap(elites[i], elites[p]);
                i=p;
            } else break;
        }
    } else if(score < elites[0].score){
        elites[0] = {angle, duration, score};
        int i=0;
        while(true){
            int l=2*i+1, r=2*i+2, largest=i;
            if(l<CEM_TOP_K && elites[l].score>elites[largest].score) largest=l;
            if(r<CEM_TOP_K && elites[r].score>elites[largest].score) largest=r;
            if(largest!=i){ std::swap(elites[i],elites[largest]); i=largest; }
            else break;
        }
    }
}

// ============================================================
// MPC Result with full trajectory
// ============================================================

struct MpcResult {
    Vec2 acc;
    bool push;
    int trials=0;
    Vec2 traj[MPC_MAX_FIXED];
    int n_fixed=0;
    double best_score=0;
};

// ============================================================
// COLLECTOR MPC OPTIMIZER
// ============================================================

static MpcResult mpc_optimize(Vec2 sp, Vec2 sv, Vec2 ap, Vec2 av,
                               const std::string& sz, Vec2 our_base,
                               const EnemySim* enemies, int n_enemies, Vec2 enemy_base,
                               std::mt19937& rng, int tick_num, int ship_id, int target_ast_id,
                               const Obstacle* obstacles=nullptr, int n_obstacles=0){
    using namespace std::chrono;
    auto t0=high_resolution_clock::now();

    double ar=ast_radius(sz), am=ast_mass(sz);
    double pdi=SHIP_RADIUS+ar+PUSH_EDGE_DIST;

    double best_score=1e18;
    bool dummy_push;
    Vec2 best_first=mpc_greedy_acc(sp,sv,ap,av,our_base,pdi,ar,dummy_push);
    Vec2 best_traj[MPC_MAX_FIXED];
    int best_n_fixed=0;

    Vec2 fixed[MPC_MAX_FIXED];
    const PushPolicy SIM_POLICY = PushPolicy::ZONE;

    Elite elites[CEM_TOP_K];
    int n_elites=0;

    // --- Phase 0: Warm-start from previous tick ---
    if(traj_cache.count(ship_id)){
        auto& cached=traj_cache[ship_id];
        if(cached.valid && cached.target_ast_id==target_ast_id){
            if(cached.n_fixed>1){
                int nf=cached.n_fixed-1;
                for(int k=0;k<nf;k++) fixed[k]=cached.accs[k+1];
                double sc=mpc_eval_collector(sp,sv,ap,av,ar,am,our_base,fixed,nf,SIM_POLICY,enemies,n_enemies,enemy_base,-1,obstacles,n_obstacles);
                if(sc<best_score){ best_score=sc; best_first=fixed[0]; for(int k=0;k<nf;k++) best_traj[k]=fixed[k]; best_n_fixed=nf; }
                double angle=atan2(fixed[0].y, fixed[0].x);
                elite_insert(elites, n_elites, angle, nf, sc);
            }
            if(cached.n_fixed>0){
                int nf=cached.n_fixed;
                for(int k=0;k<nf;k++) fixed[k]=cached.accs[k];
                double sc=mpc_eval_collector(sp,sv,ap,av,ar,am,our_base,fixed,nf,SIM_POLICY,enemies,n_enemies,enemy_base,-1,obstacles,n_obstacles);
                if(sc<best_score){ best_score=sc; best_first=fixed[0]; for(int k=0;k<nf;k++) best_traj[k]=fixed[k]; best_n_fixed=nf; }
                double angle=atan2(fixed[0].y, fixed[0].x);
                elite_insert(elites, n_elites, angle, nf, sc);
            }
        }
    }

    // --- Phase 1: Pure greedy (0 fixed steps) ---
    {
        double sc=mpc_eval_collector(sp,sv,ap,av,ar,am,our_base,fixed,0,SIM_POLICY,enemies,n_enemies,enemy_base,-1,obstacles,n_obstacles);
        if(sc<best_score){
            best_score=sc;
            best_first=mpc_greedy_acc(sp,sv,ap,av,our_base,pdi,ar,dummy_push);
            best_n_fixed=0;
        }
    }

    // --- Phase 2: Angle sweep: 36 angles x 9 durations ---
    constexpr int N_ANGLES=36;
    constexpr int DURATION_STEPS[]={1,2,3,5,8,12,16,20,25};
    constexpr int N_DURATIONS=9;
    for(int ai=0;ai<N_ANGLES;ai++){
        double theta=ai*2.0*M_PI/N_ANGLES;
        Vec2 acc_dir={std::cos(theta)*MAX_ACCEL, std::sin(theta)*MAX_ACCEL};
        for(int di=0;di<N_DURATIONS;di++){
            int K=DURATION_STEPS[di];
            if(K>MPC_MAX_FIXED) break;
            for(int k=0;k<K;k++) fixed[k]=acc_dir;
            double sc=mpc_eval_collector(sp,sv,ap,av,ar,am,our_base,fixed,K,SIM_POLICY,enemies,n_enemies,enemy_base,-1,obstacles,n_obstacles);
            if(sc<best_score){ best_score=sc; best_first=fixed[0]; for(int k=0;k<K;k++) best_traj[k]=fixed[k]; best_n_fixed=K; }
            elite_insert(elites, n_elites, theta, K, sc);
        }
    }

    // --- Phase 3: Direct-to-pushpos ---
    {
        Vec2 behind=(ap-our_base).normalized();
        Vec2 pushpos=ap+behind*pdi;
        Vec2 to_pp=(pushpos-sp).normalized(MAX_ACCEL);
        double theta_pp=atan2(to_pp.y, to_pp.x);
        for(int K:{3,5,8,12,16,20}){
            int n=std::min(K,MPC_MAX_FIXED);
            for(int k=0;k<n;k++) fixed[k]=to_pp;
            double sc=mpc_eval_collector(sp,sv,ap,av,ar,am,our_base,fixed,n,SIM_POLICY,enemies,n_enemies,enemy_base,-1,obstacles,n_obstacles);
            if(sc<best_score){ best_score=sc; best_first=fixed[0]; for(int k=0;k<n;k++) best_traj[k]=fixed[k]; best_n_fixed=n; }
            elite_insert(elites, n_elites, theta_pp, n, sc);
        }
    }

    // --- Phase 3b: Direct-to-wall-pushpos ---
    {
        double wall_y = (ap.y < SIM_HEIGHT / 2) ? 40.0 : SIM_HEIGHT - 40.0;
        double d_our = dist(ap, our_base);
        double fade = (d_our > 200) ? std::min((d_our - 200) / 300.0, 1.0) : 0.0;
        Vec2 wall_tgt = {our_base.x, our_base.y + (wall_y - our_base.y) * fade * 0.7};
        Vec2 behind_w=(ap-wall_tgt).normalized();
        Vec2 pushpos_w=ap+behind_w*pdi;
        Vec2 to_ppw=(pushpos_w-sp).normalized(MAX_ACCEL);
        double theta_ppw=atan2(to_ppw.y, to_ppw.x);
        for(int K:{3,5,8,12,16,20}){
            int n=std::min(K,MPC_MAX_FIXED);
            for(int k=0;k<n;k++) fixed[k]=to_ppw;
            double sc=mpc_eval_collector(sp,sv,ap,av,ar,am,our_base,fixed,n,SIM_POLICY,enemies,n_enemies,enemy_base,-1,obstacles,n_obstacles);
            if(sc<best_score){ best_score=sc; best_first=fixed[0]; for(int k=0;k<n;k++) best_traj[k]=fixed[k]; best_n_fixed=n; }
            elite_insert(elites, n_elites, theta_ppw, n, sc);
        }
    }

    // --- Phase 4: Direct-to-asteroid ---
    {
        Vec2 to_ast=(ap-sp).normalized(MAX_ACCEL);
        double theta_ast=atan2(to_ast.y, to_ast.x);
        for(int K:{3,5,8,12}){
            int n=std::min(K,MPC_MAX_FIXED);
            for(int k=0;k<n;k++) fixed[k]=to_ast;
            double sc=mpc_eval_collector(sp,sv,ap,av,ar,am,our_base,fixed,n,SIM_POLICY,enemies,n_enemies,enemy_base,-1,obstacles,n_obstacles);
            if(sc<best_score){ best_score=sc; best_first=fixed[0]; for(int k=0;k<n;k++) best_traj[k]=fixed[k]; best_n_fixed=n; }
            elite_insert(elites, n_elites, theta_ast, n, sc);
        }
    }

    // --- Phase 4b: Greedy ram ---
    if(n_enemies>0){
        Vec2 sim_sp=sp, sim_sv=sv, sim_ap=ap, sim_av=av;
        EnemySim sim_en[MAX_ENEMIES];
        for(int i=0;i<n_enemies;i++) sim_en[i]=enemies[i];
        int nf=std::min(MPC_HORIZON, MPC_MAX_FIXED);
        for(int t=0;t<nf;t++){
            Vec2 to_ast=(sim_ap-sim_sp);
            double dl=to_ast.length();
            fixed[t]= dl>0.1 ? to_ast.normalized(MAX_ACCEL) : Vec2{MAX_ACCEL,0};
            for(int i=0;i<n_enemies;i++){
                apply_enemy_push(sim_en[i], sim_ap, sim_av, ar, am, enemy_base);
                advance_enemy(sim_en[i], sim_ap, sim_av, enemy_base, pdi, ar, am);
            }
            bool p=should_push(sim_sp,sim_ap,our_base,ar,SIM_POLICY);
            sim_tick(sim_sp,sim_sv,fixed[t],p,sim_ap,sim_av,ar,am);
        }
        for(int K:{3,5,8,12,16,20,25}){
            int n=std::min(K,nf);
            double sc=mpc_eval_collector(sp,sv,ap,av,ar,am,our_base,fixed,n,SIM_POLICY,enemies,n_enemies,enemy_base,-1,obstacles,n_obstacles);
            if(sc<best_score){ best_score=sc; best_first=fixed[0]; for(int k=0;k<n;k++) best_traj[k]=fixed[k]; best_n_fixed=n; }
            double theta_ram=atan2(fixed[0].y, fixed[0].x);
            elite_insert(elites, n_elites, theta_ram, n, sc);
        }
    }

    // --- Phase 5a: Random exploration (50% of remaining budget) ---
    std::uniform_real_distribution<double> angle_dist(0.0, 2.0*M_PI);
    std::uniform_int_distribution<int> dur_dist(1, MPC_FIXED_STEPS);
    std::normal_distribution<double> normal_dist(0.0, 1.0);
    int trials=0;

    auto elapsed_ns=[&](){return duration_cast<nanoseconds>(high_resolution_clock::now()-t0).count();};
    long long half_budget = MPC_BUDGET_NS / 2;

    while(elapsed_ns() < half_budget){
        double a0=angle_dist(rng);
        fixed[0]={std::cos(a0)*MAX_ACCEL, std::sin(a0)*MAX_ACCEL};
        int nf=dur_dist(rng);
        for(int k=1;k<nf;k++){
            if(rng()&1){
                double ak=angle_dist(rng);
                fixed[k]={std::cos(ak)*MAX_ACCEL, std::sin(ak)*MAX_ACCEL};
            } else {
                fixed[k]=mpc_greedy_acc(sp,sv,ap,av,our_base,pdi,ar,dummy_push);
            }
        }
        double sc=mpc_eval_collector(sp,sv,ap,av,ar,am,our_base,fixed,nf,SIM_POLICY,enemies,n_enemies,enemy_base,-1,obstacles,n_obstacles);
        if(sc<best_score){ best_score=sc; best_first=fixed[0]; for(int k=0;k<nf;k++) best_traj[k]=fixed[k]; best_n_fixed=nf; }
        elite_insert(elites, n_elites, a0, nf, sc);
        trials++;
    }

    // --- Phase 5b: CEM refinement (remaining budget, 3 rounds) ---
    if(n_elites>0){
        for(int round=0; round<CEM_N_ROUNDS; round++){
            if(elapsed_ns() >= MPC_BUDGET_NS) break;
            double sigma = CEM_SIGMAS[round];
            for(int ei=0; ei<n_elites; ei++){
                if(elapsed_ns() >= MPC_BUDGET_NS) break;
                double base_angle=elites[ei].angle;
                int base_dur=elites[ei].duration;
                for(int s=0; s<3; s++){
                    if(elapsed_ns() >= MPC_BUDGET_NS) break;
                    double a0=base_angle + normal_dist(rng)*sigma;
                    fixed[0]={std::cos(a0)*MAX_ACCEL, std::sin(a0)*MAX_ACCEL};
                    int nf=base_dur;
                    for(int k=1;k<nf;k++){
                        double ak=a0 + normal_dist(rng)*sigma*0.5;
                        if(rng()&1){
                            fixed[k]={std::cos(ak)*MAX_ACCEL, std::sin(ak)*MAX_ACCEL};
                        } else {
                            fixed[k]=mpc_greedy_acc(sp,sv,ap,av,our_base,pdi,ar,dummy_push);
                        }
                    }
                    double sc=mpc_eval_collector(sp,sv,ap,av,ar,am,our_base,fixed,nf,SIM_POLICY,enemies,n_enemies,enemy_base,-1,obstacles,n_obstacles);
                    if(sc<best_score){ best_score=sc; best_first=fixed[0]; for(int k=0;k<nf;k++) best_traj[k]=fixed[k]; best_n_fixed=nf; }
                    elite_insert(elites, n_elites, a0, nf, sc);
                    trials++;
                }
            }
        }
    }

    // --- Phase 6: Push-aware decision ---
    double sc_on  = mpc_eval_collector(sp,sv,ap,av,ar,am,our_base,best_traj,best_n_fixed,SIM_POLICY,enemies,n_enemies,enemy_base, 1,obstacles,n_obstacles);
    double sc_off = mpc_eval_collector(sp,sv,ap,av,ar,am,our_base,best_traj,best_n_fixed,SIM_POLICY,enemies,n_enemies,enemy_base, 0,obstacles,n_obstacles);
    bool actual_push = (sc_on < sc_off - 0.2);

    auto& cached = traj_cache[ship_id];
    cached.valid = true;
    cached.target_ast_id = target_ast_id;
    cached.n_fixed = best_n_fixed;
    for(int k=0;k<best_n_fixed;k++) cached.accs[k]=best_traj[k];

    MpcResult res;
    res.acc = best_first;
    res.push = actual_push;
    res.trials = trials;
    res.n_fixed = best_n_fixed;
    res.best_score = best_score;
    for(int k=0;k<best_n_fixed;k++) res.traj[k]=best_traj[k];
    return res;
}

// ============================================================
// CAMPER MPC OPTIMIZER
// ============================================================

static MpcResult mpc_optimize_camper(Vec2 sp, Vec2 sv, Vec2 ap, Vec2 av,
                                      const std::string& sz, Vec2 our_base,
                                      Vec2 opp_base,
                                      const EnemySim* enemies, int n_enemies,
                                      int ast_pts,
                                      std::mt19937& rng, int ship_id, int target_ast_id){
    using namespace std::chrono;
    auto t0=high_resolution_clock::now();

    double ar=ast_radius(sz), am=ast_mass(sz);
    double pdi=SHIP_RADIUS+ar+PUSH_EDGE_DIST;

    double best_score=1e18;
    bool dummy_push;
    Vec2 best_first=mpc_greedy_acc(sp,sv,ap,av,our_base,pdi,ar,dummy_push);
    Vec2 best_traj[MPC_MAX_FIXED];
    int best_n_fixed=0;

    Vec2 fixed[MPC_MAX_FIXED];

    Elite elites[CEM_TOP_K];
    int n_elites=0;

    // --- Phase 0: Warm-start ---
    if(traj_cache.count(ship_id)){
        auto& cached=traj_cache[ship_id];
        if(cached.valid && cached.target_ast_id==target_ast_id){
            if(cached.n_fixed>1){
                int nf=cached.n_fixed-1;
                for(int k=0;k<nf;k++) fixed[k]=cached.accs[k+1];
                double sc=mpc_eval_camper(sp,sv,ap,av,ar,am,our_base,opp_base,fixed,nf,enemies,n_enemies,opp_base,ast_pts);
                if(sc<best_score){ best_score=sc; best_first=fixed[0]; for(int k=0;k<nf;k++) best_traj[k]=fixed[k]; best_n_fixed=nf; }
                double angle=atan2(fixed[0].y, fixed[0].x);
                elite_insert(elites, n_elites, angle, nf, sc);
            }
            if(cached.n_fixed>0){
                int nf=cached.n_fixed;
                for(int k=0;k<nf;k++) fixed[k]=cached.accs[k];
                double sc=mpc_eval_camper(sp,sv,ap,av,ar,am,our_base,opp_base,fixed,nf,enemies,n_enemies,opp_base,ast_pts);
                if(sc<best_score){ best_score=sc; best_first=fixed[0]; for(int k=0;k<nf;k++) best_traj[k]=fixed[k]; best_n_fixed=nf; }
                double angle=atan2(fixed[0].y, fixed[0].x);
                elite_insert(elites, n_elites, angle, nf, sc);
            }
        }
    }

    // --- Phase 1: Pure greedy ---
    {
        double sc=mpc_eval_camper(sp,sv,ap,av,ar,am,our_base,opp_base,fixed,0,enemies,n_enemies,opp_base,ast_pts);
        if(sc<best_score){
            best_score=sc;
            best_first=mpc_greedy_acc(sp,sv,ap,av,our_base,pdi,ar,dummy_push);
            best_n_fixed=0;
        }
    }

    // --- Phase 2: Angle sweep ---
    constexpr int N_ANGLES=36;
    constexpr int DURATION_STEPS[]={1,2,3,5,8,12,16,20,25};
    constexpr int N_DURATIONS=9;
    for(int ai=0;ai<N_ANGLES;ai++){
        double theta=ai*2.0*M_PI/N_ANGLES;
        Vec2 acc_dir={std::cos(theta)*MAX_ACCEL, std::sin(theta)*MAX_ACCEL};
        for(int di=0;di<N_DURATIONS;di++){
            int K=DURATION_STEPS[di];
            if(K>MPC_MAX_FIXED) break;
            for(int k=0;k<K;k++) fixed[k]=acc_dir;
            double sc=mpc_eval_camper(sp,sv,ap,av,ar,am,our_base,opp_base,fixed,K,enemies,n_enemies,opp_base,ast_pts);
            if(sc<best_score){ best_score=sc; best_first=fixed[0]; for(int k=0;k<K;k++) best_traj[k]=fixed[k]; best_n_fixed=K; }
            elite_insert(elites, n_elites, theta, K, sc);
        }
    }

    // --- Phase 3: Direct-to-pushpos ---
    {
        Vec2 behind=(ap-our_base).normalized();
        Vec2 pushpos=ap+behind*pdi;
        Vec2 to_pp=(pushpos-sp).normalized(MAX_ACCEL);
        double theta_pp=atan2(to_pp.y, to_pp.x);
        for(int K:{3,5,8,12,16,20}){
            int n=std::min(K,MPC_MAX_FIXED);
            for(int k=0;k<n;k++) fixed[k]=to_pp;
            double sc=mpc_eval_camper(sp,sv,ap,av,ar,am,our_base,opp_base,fixed,n,enemies,n_enemies,opp_base,ast_pts);
            if(sc<best_score){ best_score=sc; best_first=fixed[0]; for(int k=0;k<n;k++) best_traj[k]=fixed[k]; best_n_fixed=n; }
            elite_insert(elites, n_elites, theta_pp, n, sc);
        }
    }

    // --- Phase 4: Direct-to-asteroid ---
    {
        Vec2 to_ast=(ap-sp).normalized(MAX_ACCEL);
        double theta_ast=atan2(to_ast.y, to_ast.x);
        for(int K:{3,5,8,12}){
            int n=std::min(K,MPC_MAX_FIXED);
            for(int k=0;k<n;k++) fixed[k]=to_ast;
            double sc=mpc_eval_camper(sp,sv,ap,av,ar,am,our_base,opp_base,fixed,n,enemies,n_enemies,opp_base,ast_pts);
            if(sc<best_score){ best_score=sc; best_first=fixed[0]; for(int k=0;k<n;k++) best_traj[k]=fixed[k]; best_n_fixed=n; }
            elite_insert(elites, n_elites, theta_ast, n, sc);
        }
    }

    // --- Phase 4b: Greedy ram ---
    if(n_enemies>0){
        Vec2 sim_sp=sp, sim_sv=sv, sim_ap=ap, sim_av=av;
        EnemySim sim_en[MAX_ENEMIES];
        for(int i=0;i<n_enemies;i++) sim_en[i]=enemies[i];
        int nf=std::min(MPC_HORIZON, MPC_MAX_FIXED);
        for(int t=0;t<nf;t++){
            Vec2 to_ast=(sim_ap-sim_sp);
            double dl=to_ast.length();
            fixed[t]= dl>0.1 ? to_ast.normalized(MAX_ACCEL) : Vec2{MAX_ACCEL,0};
            for(int i=0;i<n_enemies;i++){
                apply_enemy_push(sim_en[i], sim_ap, sim_av, ar, am, opp_base);
                advance_enemy(sim_en[i], sim_ap, sim_av, opp_base, pdi, ar, am);
            }
            bool p=should_push(sim_sp,sim_ap,opp_base,ar,PushPolicy::ALWAYS);
            sim_tick(sim_sp,sim_sv,fixed[t],p,sim_ap,sim_av,ar,am);
        }
        for(int K:{3,5,8,12,16,20,25}){
            int n=std::min(K,nf);
            double sc=mpc_eval_camper(sp,sv,ap,av,ar,am,our_base,opp_base,fixed,n,enemies,n_enemies,opp_base,ast_pts);
            if(sc<best_score){ best_score=sc; best_first=fixed[0]; for(int k=0;k<n;k++) best_traj[k]=fixed[k]; best_n_fixed=n; }
            double theta_ram=atan2(fixed[0].y, fixed[0].x);
            elite_insert(elites, n_elites, theta_ram, n, sc);
        }
    }

    // --- Phase 5a: Random exploration ---
    std::uniform_real_distribution<double> angle_dist(0.0, 2.0*M_PI);
    std::uniform_int_distribution<int> dur_dist(1, MPC_FIXED_STEPS);
    std::normal_distribution<double> normal_dist(0.0, 1.0);
    int trials=0;

    auto elapsed_ns=[&](){return duration_cast<nanoseconds>(high_resolution_clock::now()-t0).count();};
    long long half_budget = CAMPER_MPC_BUDGET_NS / 2;

    while(elapsed_ns() < half_budget){
        double a0=angle_dist(rng);
        fixed[0]={std::cos(a0)*MAX_ACCEL, std::sin(a0)*MAX_ACCEL};
        int nf=dur_dist(rng);
        for(int k=1;k<nf;k++){
            if(rng()&1){
                double ak=angle_dist(rng);
                fixed[k]={std::cos(ak)*MAX_ACCEL, std::sin(ak)*MAX_ACCEL};
            } else {
                fixed[k]=mpc_greedy_acc(sp,sv,ap,av,our_base,pdi,ar,dummy_push);
            }
        }
        double sc=mpc_eval_camper(sp,sv,ap,av,ar,am,our_base,opp_base,fixed,nf,enemies,n_enemies,opp_base,ast_pts);
        if(sc<best_score){ best_score=sc; best_first=fixed[0]; for(int k=0;k<nf;k++) best_traj[k]=fixed[k]; best_n_fixed=nf; }
        elite_insert(elites, n_elites, a0, nf, sc);
        trials++;
    }

    // --- Phase 5b: CEM refinement ---
    if(n_elites>0){
        for(int round=0; round<CEM_N_ROUNDS; round++){
            if(elapsed_ns() >= CAMPER_MPC_BUDGET_NS) break;
            double sigma = CEM_SIGMAS[round];
            for(int ei=0; ei<n_elites; ei++){
                if(elapsed_ns() >= CAMPER_MPC_BUDGET_NS) break;
                double base_angle=elites[ei].angle;
                int base_dur=elites[ei].duration;
                for(int s=0; s<3; s++){
                    if(elapsed_ns() >= CAMPER_MPC_BUDGET_NS) break;
                    double a0=base_angle + normal_dist(rng)*sigma;
                    fixed[0]={std::cos(a0)*MAX_ACCEL, std::sin(a0)*MAX_ACCEL};
                    int nf=base_dur;
                    for(int k=1;k<nf;k++){
                        double ak=a0 + normal_dist(rng)*sigma*0.5;
                        if(rng()&1){
                            fixed[k]={std::cos(ak)*MAX_ACCEL, std::sin(ak)*MAX_ACCEL};
                        } else {
                            fixed[k]=mpc_greedy_acc(sp,sv,ap,av,our_base,pdi,ar,dummy_push);
                        }
                    }
                    double sc=mpc_eval_camper(sp,sv,ap,av,ar,am,our_base,opp_base,fixed,nf,enemies,n_enemies,opp_base,ast_pts);
                    if(sc<best_score){ best_score=sc; best_first=fixed[0]; for(int k=0;k<nf;k++) best_traj[k]=fixed[k]; best_n_fixed=nf; }
                    elite_insert(elites, n_elites, a0, nf, sc);
                    trials++;
                }
            }
        }
    }

    // --- Phase 6: Push-aware decision ---
    double sc_on  = mpc_eval_camper(sp,sv,ap,av,ar,am,our_base,opp_base,best_traj,best_n_fixed,enemies,n_enemies,opp_base,ast_pts, 1);
    double sc_off = mpc_eval_camper(sp,sv,ap,av,ar,am,our_base,opp_base,best_traj,best_n_fixed,enemies,n_enemies,opp_base,ast_pts, 0);
    bool actual_push = (sc_on < sc_off - 0.5);

    auto& cached = traj_cache[ship_id];
    cached.valid = true;
    cached.target_ast_id = target_ast_id;
    cached.n_fixed = best_n_fixed;
    for(int k=0;k<best_n_fixed;k++) cached.accs[k]=best_traj[k];

    MpcResult res;
    res.acc = best_first;
    res.push = actual_push;
    res.trials = trials;
    res.n_fixed = best_n_fixed;
    res.best_score = best_score;
    for(int k=0;k<best_n_fixed;k++) res.traj[k]=best_traj[k];
    return res;
}

// ── Persistent state across ticks ───────────────────────────────────────────
struct S18State {
    bool initialized = false;
    int player_index;
    double width, height;
    Vec2 our_base, opp_base;
    Vec2 corners[4];
    Vec2 camper_home;
    std::unordered_map<int, State> ship_states;
    std::unordered_map<int, int> ship_targets;
    int camper_ship_id = -1;
    int c_push_on=0, c_push_range=0, c_move=0, c_patrol=0, c_contest=0;
    int disruptor_ticks_seen=0, tick_num=0;
};

static S18State g_state;
static std::mt19937 g_rng;

static bool near_corner(Vec2 p) {
    for (int i = 0; i < 4; i++)
        if (dist(p, g_state.corners[i]) < 50.0) return true;
    return false;
}

// Output buffer
static std::string g_output;

extern "C" {

void s18_init(const char* init_json) {
    auto init = json::parse(init_json);
    g_state.player_index = init["player_index"].get<int>();
    g_state.width  = init["width"].get<double>();
    g_state.height = init["height"].get<double>();
    g_state.our_base = {g_state.player_index == 0 ? 0.0 : g_state.width, g_state.height / 2.0};
    g_state.opp_base = {g_state.player_index == 0 ? g_state.width : 0.0, g_state.height / 2.0};
    Vec2 to_our = (g_state.our_base - g_state.opp_base).normalized();
    g_state.camper_home = g_state.opp_base + to_our * CAMPER_HOME_DIST;
    g_state.corners[0] = {0, 0};
    g_state.corners[1] = {g_state.width, 0};
    g_state.corners[2] = {0, g_state.height};
    g_state.corners[3] = {g_state.width, g_state.height};
    g_state.ship_states.clear();
    g_state.ship_targets.clear();
    g_state.camper_ship_id = -1;
    g_state.c_push_on = 0;
    g_state.c_push_range = 0;
    g_state.c_move = 0;
    g_state.c_patrol = 0;
    g_state.c_contest = 0;
    g_state.disruptor_ticks_seen = 0;
    g_state.tick_num = 0;
    traj_cache.clear();
    g_state.initialized = true;
}

const char* s18_get_action(const char* state_json) {
    auto gs = json::parse(state_json);
    auto& width = g_state.width;
    auto& height = g_state.height;
    auto& our_base = g_state.our_base;
    auto& opp_base = g_state.opp_base;
    auto& camper_home = g_state.camper_home;
    g_state.tick_num++;
    int tick_num = g_state.tick_num;

    // Parse opponent ships
    std::vector<ShipInfo> opp_ships;
    if(gs.contains("opponent")&&gs["opponent"].contains("ships"))
        for(auto&os:gs["opponent"]["ships"]){ShipInfo si;si.id=os["id"].get<int>();
            si.pos={os["position"]["x"].get<double>(),os["position"]["y"].get<double>()};
            si.vel={0,0};if(os.contains("velocity"))si.vel={os["velocity"]["x"].get<double>(),os["velocity"]["y"].get<double>()};
            opp_ships.push_back(si);}

    // Detect enemy disruptor/camper near our base
    Vec2 edp={-999,-999},edv={0,0};bool edn=false;int edp_ship_idx=-1;
    for(int oi=0;oi<(int)opp_ships.size();oi++){auto&os=opp_ships[oi];double d=dist(os.pos,our_base);
        if(d<200&&(os.vel.length()<8||dot(os.vel,(Vec2{width/2,height/2}-os.pos).normalized())<3))
            if(!edn||d<dist(edp,our_base)){edp=os.pos;edv=os.vel;edp_ship_idx=oi;edn=true;}}
    if(edn)g_state.disruptor_ticks_seen=std::min(g_state.disruptor_ticks_seen+1,100);
    else g_state.disruptor_ticks_seen=std::max(g_state.disruptor_ticks_seen-3,0);
    bool escort_mode=g_state.disruptor_ticks_seen>=20;
    double release_fwd=escort_mode?RELEASE_FWD_ESCORT:RELEASE_FWD_NORMAL;

    // Parse asteroids
    std::vector<AstInfo> asts;std::unordered_map<int,size_t> ast_idx;
    for(auto&a:gs["asteroids"]){
        AstInfo ai;ai.id=a["id"].get<int>();
        ai.pos={a["position"]["x"].get<double>(),a["position"]["y"].get<double>()};
        ai.vel={a["velocity"]["x"].get<double>(),a["velocity"]["y"].get<double>()};
        ai.size=a["size"].get<std::string>();ai.points=ast_points(ai.size);
        ai.corner=near_corner(ai.pos);ai.dist_our=dist(ai.pos,our_base);ai.dist_opp=dist(ai.pos,opp_base);
        ai.baseward=dot(ai.vel,(our_base-ai.pos).normalized());
        ai.opp_baseward=dot(ai.vel,(opp_base-ai.pos).normalized());
        ai.scoring_ours=will_score_at(ai.pos,ai.vel,our_base,release_fwd);
        ai.scoring_theirs=will_score_at(ai.pos,ai.vel,opp_base,10);
        ai.opp_pushing=false;double pr=push_range_cc(ai.size);
        for(auto&os:opp_ships){double d=dist(os.pos,ai.pos);
            if((d<=pr+10&&ai.opp_baseward>1)||(d<150&&os.vel.length()>3&&dot(os.vel.normalized(),(ai.pos-os.pos).normalized())>0.8)){ai.opp_pushing=true;break;}}
        ast_idx[ai.id]=asts.size();asts.push_back(ai);}

    // Parse our ships
    std::vector<ShipInfo> our_ships;
    for(auto&s:gs["player"]["ships"]){ShipInfo si;si.id=s["id"].get<int>();
        si.pos={s["position"]["x"].get<double>(),s["position"]["y"].get<double>()};
        si.vel={0,0};if(s.contains("velocity"))si.vel={s["velocity"]["x"].get<double>(),s["velocity"]["y"].get<double>()};
        our_ships.push_back(si);if(!g_state.ship_states.count(si.id))g_state.ship_states[si.id]=State::SEEKING;}
    if(g_state.camper_ship_id==-1&&!our_ships.empty()) g_state.camper_ship_id=our_ships.back().id;

    std::vector<ShipInfo> coll_ships;ShipInfo cs={};
    for(auto&si:our_ships){if(si.id==g_state.camper_ship_id)cs=si;else coll_ships.push_back(si);}

    // ══════════════════════════════════════════════════════════════════
    // CAMPER (MPC with inline enemy sim)
    // ══════════════════════════════════════════════════════════════════
    Vec2 camper_acc={0,0};bool camper_push=false;
    int camper_tid=-1;double best_urg=0;Vec2 best_intercept=camper_home;
    for(auto&ai:asts){
        if(ai.corner||ai.scoring_ours)continue;
        if(ai.dist_opp>CAMPER_SCAN_RANGE)continue;
        bool enemy_contesting=false;
        if(ai.dist_opp<350){
            for(auto&os:opp_ships){
                double ed=dist(os.pos,ai.pos);
                if(ed<80){enemy_contesting=true;break;}
            }
        }
        if(ai.opp_baseward<0.5 && !enemy_contesting && ai.dist_opp>300)continue;
        double eta;
        if(enemy_contesting)
            eta=ai.dist_opp/MAX_VELOCITY;
        else if(ai.opp_baseward>0.5 && ai.dist_opp>BASE_RADIUS)
            eta=(ai.dist_opp-BASE_RADIUS)/ai.opp_baseward;
        else if(ai.dist_opp<300)
            eta=ai.dist_opp/MAX_VELOCITY;
        else
            eta=0;
        double urg=ai.points/std::max(eta,3.0);
        if(enemy_contesting && ai.dist_opp<300) urg*=3;
        if(ai.scoring_theirs)urg*=4;if(ai.opp_pushing)urg*=2;if(ai.size=="large")urg*=1.3;
        Vec2 vel_n=ai.vel.length()>0.5?ai.vel.normalized():(opp_base-ai.pos).normalized();
        double t_cl=dot(opp_base-ai.pos,vel_n);
        Vec2 closest=ai.pos+vel_n*std::max(t_cl,0.0);
        double miss=dist(closest,opp_base);Vec2 intercept;
        if(miss<CAMPER_HOME_DIST*1.5&&t_cl>0){
            double along=std::sqrt(std::max(0.0,CAMPER_HOME_DIST*CAMPER_HOME_DIST-miss*miss));
            intercept=closest-vel_n*along;Vec2 fb=intercept-opp_base;
            if(fb.length()>1)intercept=opp_base+fb.normalized()*CAMPER_HOME_DIST;
        }else{ intercept=opp_base+(ai.pos-opp_base).normalized()*CAMPER_HOME_DIST; }
        intercept.y=std::max(30.0,std::min(height-30,intercept.y));
        if(eta>0 && ai.opp_baseward>2){
            double camper_eta=dist(cs.pos,intercept)/MAX_VELOCITY;
            if(camper_eta>eta+3) continue;
        }
        if(urg>best_urg){best_urg=urg;camper_tid=ai.id;best_intercept=intercept;}
    }
    bool active_engage=false;
    if(camper_tid>=0&&ast_idx.count(camper_tid)){
        auto&tai=asts[ast_idx[camper_tid]];
        double d=dist(cs.pos,tai.pos);
        double engage_range=300;
        bool camper_release=will_score_at(tai.pos,tai.vel,our_base,10.0) || tai.dist_our<BASE_RADIUS;
        if(tai.baseward > 8) camper_release=true;
        if(dist(cs.pos,opp_base) > 500) camper_release=true;
        if(d<=engage_range && !camper_release){
            EnemySim enemies[MAX_ENEMIES]; int n_enemies=0;
            for(auto&os:opp_ships){
                if(n_enemies>=MAX_ENEMIES) break;
                enemies[n_enemies++]={os.pos, os.vel};
            }
            auto mpc_res=mpc_optimize_camper(cs.pos,cs.vel,tai.pos,tai.vel,tai.size,
                our_base,opp_base,enemies,n_enemies,tai.points,g_rng,g_state.camper_ship_id,tai.id);
            if(mpc_res.best_score >= 10000.0){
                if(traj_cache.count(g_state.camper_ship_id)) traj_cache[g_state.camper_ship_id].valid=false;
            } else {
                camper_acc=mpc_res.acc;
                camper_push=mpc_res.push;
                active_engage=true;g_state.c_contest++;
            }
        }
    }
    if(!active_engage){
        if(traj_cache.count(g_state.camper_ship_id)) traj_cache[g_state.camper_ship_id].valid=false;
        Vec2 target_pos=best_urg>0?best_intercept:camper_home;double dt_pos=dist(cs.pos,target_pos);
        if(dt_pos>10){camper_acc=(target_pos-cs.pos).normalized(MAX_ACCEL);g_state.c_move++;}
        else{if(cs.vel.length()>2)camper_acc=cs.vel.normalized(-std::min(MAX_ACCEL,cs.vel.length()));g_state.c_patrol++;}
    }
    // Fallback push
    if(!camper_push){
        double cs_dopp=dist(cs.pos,opp_base);
        for(auto&ai:asts){
            double d=dist(cs.pos,ai.pos);
            double pr=PUSH_RANGE_EDGE+SHIP_RADIUS+ast_radius(ai.size);
            if(d>pr)continue;
            g_state.c_push_range++;
            if(ai.dist_opp>=cs_dopp){
                camper_push=true;
                break;
            }
        }
    }
    if(tick_num<35) camper_push=false;
    if(camper_push)g_state.c_push_on++;

    // ══════════════════════════════════════════════════════════════════
    // COLLECTOR ASSIGNMENT
    // ══════════════════════════════════════════════════════════════════
    struct Candidate{int sid,aid;double score;};
    std::vector<Candidate> cands;
    for(auto&si:coll_ships){
        if(g_state.ship_states[si.id]==State::PUSHING&&g_state.ship_targets.count(si.id)){
            int tid=g_state.ship_targets[si.id];if(ast_idx.count(tid)){auto&ai=asts[ast_idx[tid]];
                bool enemy_contesting_ast=false;
                for(auto&os:opp_ships){if(dist(os.pos,ai.pos)<200){enemy_contesting_ast=true;break;}}
                bool keep = enemy_contesting_ast
                    ? (!ai.corner && ai.dist_our>BASE_RADIUS)
                    : (!ai.corner && !ai.scoring_ours && !ai.scoring_theirs);
                if(keep) cands.push_back({si.id,tid,1e9});}}
        for(auto&ai:asts){
            if(ai.corner||ai.scoring_ours)continue;
            Vec2 pd=compute_push_dir(ai.pos,our_base,edp,escort_mode),bh=pd*-1;
            double pdi=push_dist_cc(ai.size);Vec2 pp=ai.pos+bh*pdi;
            double rd=dist(si.pos,pp);Vec2 dtp=(pp-si.pos).normalized();
            double vt=dot(si.vel,dtp),es=std::max((vt+MAX_VELOCITY)*0.5,MAX_VELOCITY*0.25);
            double app=rd/es,pt=estimate_push_ticks(ai.size,ai.baseward);
            double et=escort_mode&&ai.dist_our>BASE_RADIUS+50?ai.dist_our/(MAX_VELOCITY*0.6):0;
            double total=std::max(app+pt+et*0.3,1.0);double score=ai.points/total;
            if(ai.baseward>3)score*=1+std::min(ai.baseward/MAX_VELOCITY,1.0)*0.5;
            if(ai.baseward<-5)score*=std::max(0.1, 1.0+ai.baseward/15.0);
            if(ai.opp_pushing)score*=2;if(ai.scoring_theirs&&!ai.opp_pushing)score*=0.15;
            double od=dist(si.pos,ai.pos);
            for(auto&os:opp_ships)if(dist(os.pos,ai.pos)<od*0.5&&!ai.opp_pushing){score*=0.4;break;}
            if(ai.dist_our<ai.dist_opp)score*=1.15;
            if(ai.dist_opp<200)score*=0.1;
            if(escort_mode){Vec2 ab=our_base-ai.pos;double pl=ab.length();
                if(pl>1){Vec2 abn=ab.normalized();double pr=dot(edp-ai.pos,abn);
                    if(pr>0&&pr<pl&&dist(ai.pos+abn*pr,edp)<150)score*=0.4;}
                if(ai.dist_our<dist(our_base,edp)*0.5)score*=1.4;}
            for(auto&os:opp_ships)if(dist(os.pos,our_base)<dist(os.pos,opp_base)&&dist(os.pos,ai.pos)<200&&dist(os.pos,ai.pos)>od*0.3){score*=1.5;break;}
            {double wd=std::min(ai.pos.y, height-ai.pos.y);
            if(wd<120)score*=1.0+(120-wd)/120.0*0.4;}
            cands.push_back({si.id,ai.id,score});}}
    std::sort(cands.begin(),cands.end(),[](auto&a,auto&b){return a.score>b.score;});
    std::unordered_set<int> usS,usA;std::unordered_map<int,int> asgn;
    for(auto&c:cands){if(usS.count(c.sid)||usA.count(c.aid))continue;asgn[c.sid]=c.aid;usS.insert(c.sid);usA.insert(c.aid);}

    // ══════════════════════════════════════════════════════════════════
    // COLLECTOR MOVEMENT (MPC with optional enemy awareness)
    // ══════════════════════════════════════════════════════════════════
    json commands=json::array();

    for(auto&si:coll_ships){
        State&st=g_state.ship_states[si.id];
        if(st==State::PUSHING){bool g=!asgn.count(si.id),ch=!g&&g_state.ship_targets.count(si.id)&&asgn[si.id]!=g_state.ship_targets[si.id];if(g||ch)st=State::SEEKING;}
        if(asgn.count(si.id)) g_state.ship_targets[si.id]=asgn[si.id];
        Vec2 acc={0,0};bool pf=false;

        if(asgn.count(si.id) && ast_idx.count(asgn[si.id])){
            auto&ai=asts[ast_idx[asgn[si.id]]];
            bool enemy_near=false;
            for(auto&os:opp_ships){
                if(dist(os.pos,ai.pos)<200){enemy_near=true;break;}
            }
            double df=ai.dist_our<300?13.5:RELEASE_FWD_NORMAL;
            bool will_release;
            if(enemy_near){
                will_release=ai.dist_our<BASE_RADIUS;
            } else {
                will_release=ai.dist_our<BASE_RADIUS||will_score_at(ai.pos,ai.vel,our_base,df);
            }
            if(!will_release){
                EnemySim coll_enemies[MAX_ENEMIES]; int coll_n_enemies=0;
                double our_d=dist(si.pos,ai.pos);
                double our_eta=our_d/MAX_VELOCITY;
                double eta_threshold=std::max(our_eta*2.0, (double)MPC_HORIZON);
                double best_enemy_d=1e9;
                int best_enemy_idx=-1;
                for(int oi=0;oi<(int)opp_ships.size();oi++){
                    auto&os=opp_ships[oi];
                    double od=dist(os.pos,ai.pos);
                    if(od<600){
                        double enemy_eta=od/MAX_VELOCITY;
                        if(enemy_eta<eta_threshold && od<best_enemy_d){
                            best_enemy_d=od;
                            best_enemy_idx=oi;
                        }
                    }
                }
                if(best_enemy_idx>=0){
                    coll_enemies[0]={opp_ships[best_enemy_idx].pos, opp_ships[best_enemy_idx].vel};
                    coll_n_enemies=1;
                }
                if(escort_mode && edn && coll_n_enemies<MAX_ENEMIES && edp_ship_idx!=best_enemy_idx && ai.dist_our<400){
                    coll_enemies[coll_n_enemies++]={edp, edv};
                }

                Obstacle coll_obs[MAX_OBSTACLES]; int coll_n_obs=0;
                for(auto&oi:asts){
                    if(oi.id==ai.id) continue;
                    double od=dist(ai.pos,oi.pos);
                    if(od<300 && coll_n_obs<MAX_OBSTACLES){
                        coll_obs[coll_n_obs++]={oi.pos, oi.vel, ast_radius(oi.size), ast_mass(oi.size)};
                    }
                }

                g_anticamper = (escort_mode && edn && ai.dist_our < 500);
                g_camper_pos = edp;
                auto mpc_res=mpc_optimize(si.pos,si.vel,ai.pos,ai.vel,ai.size,our_base,
                    coll_enemies,coll_n_enemies,opp_base,g_rng,tick_num,si.id,ai.id,
                    coll_obs,coll_n_obs);
                g_anticamper = false;
                if(mpc_res.best_score >= 999.0){
                    if(traj_cache.count(si.id)) traj_cache[si.id].valid=false;
                    st=State::SEEKING;
                    Vec2 ctr={width/2,height/2};if(dist(si.pos,ctr)>50)acc=(ctr-si.pos).normalized(MAX_ACCEL);
                } else {
                    acc=mpc_res.acc; pf=mpc_res.push;
                    st=State::PUSHING;
                }
            } else {
                st=State::SEEKING;
                if(traj_cache.count(si.id)) traj_cache[si.id].valid=false;
            }
        } else {
            if(traj_cache.count(si.id)) traj_cache[si.id].valid=false;
            Vec2 ctr={width/2,height/2};if(dist(si.pos,ctr)>50)acc=(ctr-si.pos).normalized(MAX_ACCEL*0.5);st=State::SEEKING;
        }
        // Opportunistic push near enemy base
        if(!pf && dist(si.pos,opp_base)<300){
            for(auto&ai:asts){
                double d_sa=dist(si.pos,ai.pos);
                double push_r=PUSH_RANGE_EDGE+SHIP_RADIUS+ast_radius(ai.size);
                if(d_sa>=push_r) continue;
                Vec2 push_dir=(ai.pos-si.pos).normalized();
                Vec2 to_ebase=(opp_base-ai.pos).normalized();
                if(dot(push_dir,to_ebase)<-0.3){
                    pf=true;
                    break;
                }
            }
        }
        commands.push_back({{"ship_id",si.id},{"acceleration",{{"x",acc.x},{"y",acc.y}}},{"push",pf}});
    }

    commands.push_back({{"ship_id",g_state.camper_ship_id},{"acceleration",{{"x",camper_acc.x},{"y",camper_acc.y}}},{"push",camper_push}});

    g_output = json{{"commands", commands}}.dump();
    return g_output.c_str();
}

void s18_reset() {
    g_state.ship_states.clear();
    g_state.ship_targets.clear();
    g_state.camper_ship_id = -1;
    g_state.c_push_on = 0;
    g_state.c_push_range = 0;
    g_state.c_move = 0;
    g_state.c_patrol = 0;
    g_state.c_contest = 0;
    g_state.disruptor_ticks_seen = 0;
    g_state.tick_num = 0;
    traj_cache.clear();
    g_anticamper = false;
    g_camper_pos = {-999, -999};
    g_rng.seed(std::random_device{}());
}

} // extern "C"

// Plays many 1v1 matches at once, far faster than the Python version.
//
// This is a C++ copy of what env.py, rl/obs.py and rewards.py do, on top of the same physics engine
// (RocketSim 2.2.1). check_fastsim.py compares the two: run it after changing anything here or there.
// Build with: python build.py

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "RocketSim.h"

using namespace RocketSim;

constexpr int TICK_SKIP = 8, N_PADS = 34, CAR_SIZE = 29, OBS_SIZE = 9 + N_PADS + 8 + CAR_SIZE + 7 + CAR_SIZE + 6;
constexpr int N_ACTIONS = 90, START_CAR = 23, START_SIZE = 9 + 2 * START_CAR, CHUNK = 4;
constexpr float POS_COEF = 1 / 2300.f, VEL_COEF = 1 / 2300.f, ANG_COEF = 1 / 5.5f;
constexpr float MAX_FLIP_TIME = 1.25f, FLIP_TORQUE_TIME = 0.65f, GOAL_LINE = 5215.5f;
constexpr int AIR_TOUCH_GAP = 4, MOST_AIR_TOUCHES = 8;
constexpr int TOUCH_COOLDOWN = 15, NO_TOUCH_TICKS = 12 * 120, MAX_TICKS = 90 * 120;
enum Done : int8_t { RUNNING = 0, TERMINATED = 1, TRUNCATED = 2 };

// Same order as WEIGHTS and METRICS in fastsim.py
struct Weights {
    float touch, strong_touch, speed_to_ball, face_ball, in_air, ball_to_goal, goal, concede, aerial_goal,
        boost_pickup, boost_keep, demo, aerial_touch, air_dribble, flip_reset, reset_shot;
};
struct Metrics {
    float touches, aerial_touches, touch_height, flip_resets, goals, aerial_goals, demos, speed, in_air, boost, air_dribbles;
};
constexpr int N_METRICS = sizeof(Metrics) / sizeof(float);

struct Buffers {  // numpy arrays owned by Python; car i is in match i / 2, on team i % 2
    float *obs, *final_obs, *rewards;
    int8_t *done, *scorer;
    float *metrics;
    const int64_t* actions;
};

struct CarView {
    float pos[3], vel[3], ang[3], rot[3][3];  // columns of rot: forward, right, up
    float boost, demo_timer, flip_time_left;
    bool on_ground, has_flip, jumping, flipping, supersonic;
};

struct Memory {  // what the rewards remember about a car
    float boost;
    bool demoed, had_flip, has_reset;
    int air_touches, since_touch, air_wait, air_paid;
};

static float dot3(const float* a, const float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static void store(float* out, const Vec& v) { out[0] = v.x, out[1] = v.y, out[2] = v.z; }

struct Match {
    Arena* arena = nullptr;
    Car* cars[2] = {};
    BoostPad* pads[N_PADS] = {};  // in the order of PAD_LOCATIONS in rl/obs.py
    int touches[2] = {};
    float prev_action[2][8] = {};
    CarView view[2];
    float ball[9], pad_timers[N_PADS];
    Memory memory[2];
    float last_ball_vel[3];
    int last_touch_car = -1;
    bool last_touch_in_air = false;
    int ticks = 0, last_touch_tick = 0;
    std::mt19937_64 rng;

    static void on_touch(Arena*, Car* car, void* self) {
        auto m = static_cast<Match*>(self);
        m->touches[car == m->cars[0] ? 0 : 1]++;
    }

    void create(const float* pad_xy, uint64_t seed) {
        rng.seed(seed);
        arena = Arena::Create(GameMode::SOCCAR);
        arena->SetBallTouchCallback(on_touch, this);
        MutatorConfig config(GameMode::SOCCAR);
        config.gravity = Vec(0, 0, -650);
        config.boostUsedPerSecond = 33.3f;
        arena->SetMutatorConfig(config);
        for (int i = 0; i < N_PADS; i++)
            for (BoostPad* pad : arena->GetBoostPads())
                if (std::abs(pad->config.pos.x - pad_xy[2 * i]) < 20 && std::abs(pad->config.pos.y - pad_xy[2 * i + 1]) < 20)
                    pads[i] = pad;
    }

    bool ready() const {
        for (auto pad : pads)
            if (!pad) return false;
        return true;
    }

    // Reads everything we need out of the physics engine
    void look() {
        BallState b = arena->ball->GetState();
        store(ball, b.pos), store(ball + 3, b.vel), store(ball + 6, b.angVel);
        for (int i = 0; i < N_PADS; i++) pad_timers[i] = pads[i]->_internalState.cooldown;
        for (int c = 0; c < 2; c++) {
            CarState s = cars[c]->GetState();
            CarView& v = view[c];
            store(v.pos, s.pos), store(v.vel, s.vel), store(v.ang, s.angVel);
            for (int r = 0; r < 3; r++)
                v.rot[r][0] = s.rotMat.forward[r], v.rot[r][1] = s.rotMat.right[r], v.rot[r][2] = s.rotMat.up[r];
            v.boost = s.boost;
            v.demo_timer = s.demoRespawnTimer;
            v.on_ground = s.wheelsWithContact[0] + s.wheelsWithContact[1] + s.wheelsWithContact[2] + s.wheelsWithContact[3] >= 3;
            v.has_flip = !s.hasDoubleJumped && !s.hasFlipped && s.airTimeSinceJump < MAX_FLIP_TIME;
            v.flip_time_left = v.has_flip ? std::max(0.f, MAX_FLIP_TIME - s.airTimeSinceJump) : 0;
            v.jumping = s.isJumping;
            v.flipping = s.hasFlipped && s.flipTime < FLIP_TORQUE_TIME;
            v.supersonic = s.supersonicTime > 0;
        }
    }

    void set_state(const float* start) {
        BallState b;
        b.pos = Vec(start[0], start[1], start[2]);
        b.vel = Vec(start[3], start[4], start[5]);
        b.angVel = Vec(start[6], start[7], start[8]);
        arena->ball->SetState(b);
        for (int c = 0; c < 2; c++) {
            if (cars[c]) arena->RemoveCar(cars[c]);
            cars[c] = nullptr;
        }
        for (int c = 0; c < 2; c++) {
            cars[c] = arena->AddCar(c ? Team::ORANGE : Team::BLUE, CAR_CONFIG_OCTANE);
            const float* s = start + 9 + c * START_CAR;
            CarState state;
            state.pos = Vec(s[0], s[1], s[2]);
            state.vel = Vec(s[3], s[4], s[5]);
            state.angVel = Vec(s[6], s[7], s[8]);
            state.rotMat = RotMat(Vec(s[9], s[12], s[15]), Vec(s[10], s[13], s[16]), Vec(s[11], s[14], s[17]));
            state.boost = s[18];
            state.isOnGround = s[19] > 0;
            for (bool& wheel : state.wheelsWithContact) wheel = s[19] > 0;
            state.hasJumped = s[20] > 0;
            state.hasFlipped = s[21] > 0;
            state.flipTime = s[22];
            state.isFlipping = state.hasFlipped && state.flipTime < FLIP_TORQUE_TIME;
            cars[c]->SetState(state);
            touches[c] = 0;
        }
        for (auto pad : pads) pad->SetState(BoostPadState());
        memset(prev_action, 0, sizeof prev_action);
        ticks = last_touch_tick = 0;
        last_touch_car = -1;
        look();
        for (int c = 0; c < 2; c++)
            memory[c] = {view[c].boost, view[c].demo_timer > 0, view[c].has_flip, false, 0, TOUCH_COOLDOWN, 0, 0};
        memcpy(last_ball_vel, ball + 3, sizeof last_ball_vel);
    }

    // rl/obs.py: _write_car
    static void write_car(float* out, const CarView& v, float turn) {
        out[28] = std::max(0.f, v.demo_timer) / 3;
        if (out[28] > 0) return;
        const float t[3] = {turn, turn, 1};
        for (int r = 0; r < 3; r++) {
            out[r] = v.pos[r] * t[r] * POS_COEF;
            out[3 + r] = v.rot[r][0] * t[r];
            out[6 + r] = v.rot[r][2] * t[r];
            out[9 + r] = v.vel[r] * t[r] * VEL_COEF;
            out[12 + r] = v.ang[r] * t[r] * ANG_COEF;
            const float axis[3] = {v.rot[0][r], v.rot[1][r], v.rot[2][r]};
            out[15 + r] = dot3(v.vel, axis) * VEL_COEF;
            out[18 + r] = dot3(v.ang, axis) * ANG_COEF;
        }
        out[21] = v.boost / 100;
        out[22] = v.on_ground && !v.jumping;
        out[23] = v.has_flip;
        out[24] = v.flip_time_left / MAX_FLIP_TIME;
        out[25] = v.jumping, out[26] = v.flipping, out[27] = v.supersonic;
    }

    // rl/obs.py: build_obs. Rotating the field doesn't change anything seen from inside the car.
    void observe(int c, float* out) const {
        const CarView &me = view[c], &opp = view[1 - c];
        const float turn = c ? -1.f : 1.f, t[3] = {turn, turn, 1};
        memset(out, 0, OBS_SIZE * sizeof(float));
        for (int r = 0; r < 3; r++) {
            out[r] = ball[r] * t[r] * POS_COEF;
            out[3 + r] = ball[3 + r] * t[r] * VEL_COEF;
            out[6 + r] = ball[6 + r] * t[r] * ANG_COEF;
        }
        for (int i = 0; i < N_PADS; i++) out[9 + i] = 1 / (1 + pad_timers[c ? N_PADS - 1 - i : i]);
        memcpy(out + 43, prev_action[c], sizeof prev_action[c]);
        write_car(out + 51, me, turn);
        float to_ball[3], ball_vel[3], to_opp[3], opp_vel[3];
        for (int r = 0; r < 3; r++) {
            to_ball[r] = ball[r] - me.pos[r], ball_vel[r] = ball[3 + r] - me.vel[r];
            to_opp[r] = opp.pos[r] - me.pos[r], opp_vel[r] = opp.vel[r] - me.vel[r];
        }
        write_car(out + 87, opp, turn);
        for (int r = 0; r < 3; r++) {
            const float axis[3] = {me.rot[0][r], me.rot[1][r], me.rot[2][r]};
            out[80 + r] = dot3(to_ball, axis) * POS_COEF;
            out[83 + r] = dot3(ball_vel, axis) * VEL_COEF;
            if (opp.demo_timer <= 0) {
                out[116 + r] = dot3(to_opp, axis) * POS_COEF;
                out[119 + r] = dot3(opp_vel, axis) * VEL_COEF;
            }
        }
        out[86] = std::sqrt(dot3(to_ball, to_ball)) * POS_COEF;
    }

    // rewards.py: get_rewards
    void score(const Weights& w, int scorer, float* rewards, Metrics& stats) {
        const float bx = ball[0], by = ball[1], bz = ball[2], *bv = ball + 3;
        const float change[3] = {bv[0] - last_ball_vel[0], bv[1] - last_ball_vel[1], bv[2] - last_ball_vel[2]};
        const float hit = std::sqrt(dot3(change, change));
        float progress = 0;
        for (int sign : {1, -1}) {
            const float d[3] = {-bx, sign * 5120 - by, 320 - bz};
            progress += sign * dot3(bv, d) / std::sqrt(dot3(d, d) + 1);
        }
        progress /= 6000;
        rewards[0] = rewards[1] = 0;
        for (int c = 0; c < 2; c++) {
            const CarView& v = view[c];
            Memory& mem = memory[c];
            const float side = c ? -1.f : 1.f;
            float r = w.ball_to_goal * progress * side;
            const bool demoed = v.demo_timer > 0;
            if (demoed) {
                if (!mem.demoed) {
                    r -= w.demo;
                    stats.demos++;
                    rewards[1 - c] += w.demo;
                }
                mem.air_touches = 0, mem.has_reset = false, mem.air_wait = mem.air_paid = 0;
            } else {
                const float d[3] = {bx - v.pos[0], by - v.pos[1], bz - v.pos[2]};
                const float dist = std::sqrt(dot3(d, d)) + 1e-6f;
                const float forward[3] = {v.rot[0][0], v.rot[1][0], v.rot[2][0]};
                r += w.speed_to_ball * std::max(0.f, dot3(v.vel, d) / dist / 2300);
                r += w.face_ball * dot3(forward, d) / dist;
                r += w.boost_keep * std::sqrt(v.boost / 100);
                const bool airborne = !v.on_ground;
                if (airborne) {
                    r += w.in_air;
                    stats.in_air++;
                }
                stats.speed += std::sqrt(dot3(v.vel, v.vel));
                stats.boost += v.boost;
                if (!mem.demoed && v.boost > mem.boost)
                    r += w.boost_pickup * (std::sqrt(v.boost / 100) - std::sqrt(mem.boost / 100));

                mem.since_touch++;
                mem.air_wait = std::max(0, mem.air_wait - 1);
                const bool open_air = v.pos[2] > 300 && std::abs(v.pos[0]) < 3900 && std::abs(v.pos[1]) < 4950 && v.pos[2] < 1900;
                const bool got_reset = v.has_flip && !mem.had_flip && open_air && dist < 220;
                if (got_reset) {
                    r += w.flip_reset;
                    stats.flip_resets++;
                    mem.has_reset = true;
                }
                if (touches[c] > 0) {
                    stats.touches++;
                    stats.touch_height += bz;
                    if (mem.since_touch >= TOUCH_COOLDOWN) r += w.touch;
                    mem.since_touch = 0;
                    const float strength = std::min(1.f, std::max(0.f, (hit - 500) / 2300));
                    r += w.strong_touch * strength;
                    const bool in_air_touch = open_air && (airborne || got_reset) && bz > 350;
                    if (in_air_touch) {
                        const float height = std::min(1.f, (bz - 250) / 1200);
                        const float useful = 0.15f + 0.85f * std::min(1.f, std::max(0.f, side * change[1] / 1500));
                        r += w.aerial_touch * height * useful;
                        stats.aerial_touches++;
                        if (mem.air_wait == 0 && mem.air_paid < MOST_AIR_TOUCHES) {
                            if (mem.air_touches) {
                                r += w.air_dribble * (0.3f + 0.7f * std::min(1.f, std::max(0.f, side * bv[1] / 1000)));
                                stats.air_dribbles++;
                                mem.air_paid++;
                            }
                            mem.air_wait = AIR_TOUCH_GAP;
                        }
                        mem.air_touches++;
                        if (mem.has_reset && v.flipping) {
                            r += w.reset_shot * strength;
                            mem.has_reset = false;
                        }
                    }
                    last_touch_car = c, last_touch_in_air = in_air_touch;
                }
                if (!airborne && !(open_air && dist < 220))
                    mem.air_touches = 0, mem.has_reset = false, mem.air_wait = mem.air_paid = 0;
                mem.had_flip = v.has_flip;
            }
            mem.boost = v.boost, mem.demoed = demoed;
            if (scorer >= 0) {
                if (scorer == c) {
                    r += w.goal * (0.7f + 0.3f * std::min(1.f, std::abs(bv[1]) / 4000));
                    if (last_touch_car == c && last_touch_in_air) {
                        r += w.aerial_goal;
                        stats.aerial_goals++;
                    }
                } else {
                    r -= w.concede;
                }
            }
            rewards[c] += r;
        }
        if (scorer >= 0) stats.goals++;
        memcpy(last_ball_vel, bv, sizeof last_ball_vel);
        rewards[0] /= 100, rewards[1] /= 100;
    }

    // One decision for both cars: 8 physics ticks. New controls take effect after the first one.
    void step(int index, const Buffers& io, const float* table, const Weights& w, const float* starts, int n_starts) {
        touches[0] = touches[1] = 0;
        arena->Step(1);
        for (int c = 0; c < 2; c++) {
            const float* a = table + 8 * io.actions[2 * index + c];
            memcpy(prev_action[c], a, 8 * sizeof(float));
            CarControls k;
            k.throttle = a[0], k.steer = a[1], k.pitch = a[2], k.yaw = a[3], k.roll = a[4];
            k.jump = a[5] != 0, k.boost = a[6] != 0, k.handbrake = a[7] != 0;
            cars[c]->controls = k;
        }
        arena->Step(TICK_SKIP - 1);
        ticks += TICK_SKIP;
        look();

        const int scorer = std::abs(ball[1]) > GOAL_LINE ? (ball[1] > 0 ? 0 : 1) : -1;
        Metrics stats{};
        score(w, scorer, io.rewards + 2 * index, stats);
        memcpy(io.metrics + N_METRICS * index, &stats, sizeof stats);
        io.scorer[index] = scorer;

        if (touches[0] || touches[1]) last_touch_tick = ticks;
        const bool timeout = ticks - last_touch_tick >= NO_TOUCH_TICKS || ticks >= MAX_TICKS;
        const Done done = scorer >= 0 ? TERMINATED : timeout ? TRUNCATED : RUNNING;
        io.done[2 * index] = io.done[2 * index + 1] = done;
        if (done != RUNNING) {
            for (int c = 0; c < 2; c++) observe(c, io.final_obs + OBS_SIZE * (2 * index + c));
            if (n_starts) set_state(starts + START_SIZE * (rng() % n_starts));
        }
        for (int c = 0; c < 2; c++) observe(c, io.obs + OBS_SIZE * (2 * index + c));
    }
};

struct Job {  // matches [next, end) still have to be stepped
    int next, end, unfinished;
};

struct Simulators {
    std::vector<Match> matches;
    Buffers io;
    std::vector<float> table, starts;
    Weights weights{};
    int n_groups;
    std::vector<Job> jobs;  // one per group of matches
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable work, finished;
    bool stopping = false;

    // Threads grab a few matches at a time, so fast cores automatically do more than slow ones.
    void run() {
        std::unique_lock lock(mutex);
        while (true) {
            Job* job = nullptr;
            for (Job& j : jobs)
                if (j.next < j.end) { job = &j; break; }
            if (!job) {
                if (stopping) return;
                work.wait(lock);
                continue;
            }
            const int first = job->next, last = std::min(first + CHUNK, job->end);
            job->next = last;
            lock.unlock();
            for (int i = first; i < last; i++)
                matches[i].step(i, io, table.data(), weights, starts.data(), int(starts.size()) / START_SIZE);
            lock.lock();
            if ((job->unfinished -= last - first) == 0) finished.notify_all();
        }
    }
};

#define EXPORT extern "C" __declspec(dllexport)

EXPORT int fs_sizes(int* out) {
    out[0] = OBS_SIZE, out[1] = START_SIZE, out[2] = N_METRICS, out[3] = sizeof(Weights) / sizeof(float);
    return 1;
}

EXPORT Simulators* fs_create(const char* mesh_folder, int n_matches, int n_groups, int n_threads, const float* table,
                             const float* pad_xy, uint64_t seed, Buffers io) {
    if (GetStage() != RocketSimStage::INITIALIZED) Init(mesh_folder, true);
    auto s = new Simulators;
    s->io = io, s->n_groups = n_groups;
    s->table.assign(table, table + 8 * N_ACTIONS);
    s->matches = std::vector<Match>(n_matches);
    std::mt19937_64 seeds(seed);
    for (Match& m : s->matches) {
        m.create(pad_xy, seeds());
        if (!m.ready()) return nullptr;
    }
    s->jobs.assign(n_groups, Job{0, 0, 0});
    for (int i = 0; i < n_threads; i++) s->threads.emplace_back([s] { s->run(); });
    return s;
}

EXPORT void fs_set_weights(Simulators* s, const float* w) { memcpy(&s->weights, w, sizeof(Weights)); }

EXPORT void fs_set_starts(Simulators* s, const float* starts, int first, int count, int total) {
    s->starts.resize(size_t(total) * START_SIZE);
    memcpy(s->starts.data() + size_t(first) * START_SIZE, starts, size_t(count) * START_SIZE * sizeof(float));
}

EXPORT void fs_reset(Simulators* s, int match, const float* start) {  // start = null: a random one
    Match& m = s->matches[match];
    m.set_state(start ? start : s->starts.data() + START_SIZE * (m.rng() % (s->starts.size() / START_SIZE)));
    for (int c = 0; c < 2; c++) m.observe(c, s->io.obs + OBS_SIZE * (2 * match + c));
}

EXPORT void fs_begin(Simulators* s, int group) {
    const int n = int(s->matches.size());
    {
        std::lock_guard lock(s->mutex);
        const int first = n * group / s->n_groups, last = n * (group + 1) / s->n_groups;
        s->jobs[group] = {first, last, last - first};
    }
    s->work.notify_all();
}

EXPORT void fs_wait(Simulators* s, int group) {
    std::unique_lock lock(s->mutex);
    s->finished.wait(lock, [&] { return s->jobs[group].unfinished == 0; });
}

EXPORT void fs_destroy(Simulators* s) {
    {
        std::lock_guard lock(s->mutex);
        s->stopping = true;
    }
    s->work.notify_all();
    for (auto& t : s->threads) t.join();
    for (Match& m : s->matches) delete m.arena;
    delete s;
}

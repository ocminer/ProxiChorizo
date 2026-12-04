// ProxiChorizo - Copyright (c) 2026 suprnova.cc. ProxiChorizo License 1.0; see LICENSE.
// Optional per-GPU tuning: power limit, core clock lock, core and memory clock offsets, memory
// clock lock, fan speed. Self-contained (no miner types) so both backends include it unchanged.
//
// Nothing here runs unless one of the options is given. Every setting is tried on its own: where
// the driver refuses it (not root, card or driver without that control, value outside the range
// the card reports) one line says so and mining goes on with the card as it was. What was changed
// is put back when the miner exits or is interrupted. The miner's CPU check of every share is the
// guard for clock offsets: note_invalid() takes an offset back after repeated wrong results.
#pragma once
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN   // keep winsock.h out: the miner includes winsock2.h itself
#endif
#include <windows.h>
#else
#include <dirent.h>
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace pxtune {
constexpr int UNSET = INT_MIN;
// One value for every GPU, or a comma list in the order of the selected GPUs (the last repeats).
struct List {
    std::vector<int> v;
    bool set() const { return !v.empty(); }
    int at(size_t gpu) const { return v.empty() ? UNSET : v[gpu < v.size() ? gpu : v.size() - 1]; }
};
struct Settings {
    List plimit, lock_cclock, core_offset, mem_clock, mem_offset, fan;
    bool any() const { return plimit.set() || lock_cclock.set() || core_offset.set() || mem_clock.set() || mem_offset.set() || fan.set(); }
};
static const char *USAGE =
    "GPU tuning (optional; needs root or administrator rights; without them the setting is skipped and mining continues):\n"
    "  --plimit W         power limit in watts, within the range the card reports\n"
    "  --lock-cclock MHz  lock the core clock\n"
    "  --core-offset MHz  shift the core clock curve (positive: the same clock at a lower voltage point); wrong results take it back\n"
    "  --mem-clock MHz    lock the memory clock\n"
    "  --mem-offset MHz   shift the memory clock\n"
    "  --fan PCT          fixed fan speed in percent\n"
    "                     every option takes one value for all GPUs or a comma list in GPU order; the previous state returns at exit\n";

static bool parse_list(const char *text, List &out) {
    out.v.clear();
    const char *p = text;
    while (*p) {
        char *end = nullptr; const long x = strtol(p, &end, 10);
        if (end == p || x < -100000 || x > 100000) { out.v.clear(); return false; }
        out.v.push_back((int)x); p = end;
        if (*p == ',') ++p; else if (*p) { out.v.clear(); return false; }
    }
    return !out.v.empty();
}
// Consumes a tuning option and its value; false when `a` is not one. A bad value sets `error`.
static bool parse_opt(const std::string &a, int &i, int argc, char **argv, Settings &s, std::string &error) {
    List *target = a == "--plimit" ? &s.plimit : a == "--lock-cclock" ? &s.lock_cclock : a == "--core-offset" ? &s.core_offset :
                   a == "--mem-clock" ? &s.mem_clock : a == "--mem-offset" ? &s.mem_offset : a == "--fan" ? &s.fan : nullptr;
    if (!target) return false;
    if (i + 1 >= argc || !parse_list(argv[i + 1], *target)) error = a + " needs a number or a comma list of numbers";
    if (i + 1 < argc) ++i;
    return true;
}

typedef std::function<void(const std::string &)> Log;

// ---- NVIDIA: the driver's management library, loaded only when a tuning option is given ----------
namespace nv {
typedef void *Dev;
struct ClockOffset { unsigned version, type, pstate; int offset, min, max; };  // nvmlClockOffset_v1_t
static int (*Init)() = nullptr;
static const char *(*ErrorString)(int) = nullptr;
static int (*ByBus)(const char *, Dev *) = nullptr;
static int (*PlGet)(Dev, unsigned *) = nullptr, (*PlSet)(Dev, unsigned) = nullptr, (*PlRange)(Dev, unsigned *, unsigned *) = nullptr;
static int (*LockGpu)(Dev, unsigned, unsigned) = nullptr, (*UnlockGpu)(Dev) = nullptr;
static int (*LockMem)(Dev, unsigned, unsigned) = nullptr, (*UnlockMem)(Dev) = nullptr;
static int (*OffGet)(Dev, ClockOffset *) = nullptr, (*OffSet)(Dev, ClockOffset *) = nullptr;
static int (*NumFans)(Dev, unsigned *) = nullptr, (*FanRange)(Dev, unsigned *, unsigned *) = nullptr;
static int (*FanSet)(Dev, unsigned, unsigned) = nullptr, (*FanDefault)(Dev, unsigned) = nullptr;
static bool loaded = false;
static bool load() {
    static std::once_flag once;
    std::call_once(once, [] {
#ifdef _WIN32
        HMODULE h = LoadLibraryA("nvml.dll");
        if (!h) h = LoadLibraryA("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll");
        if (!h) return;
        auto sym = [&](const char *n) { return (void *)GetProcAddress(h, n); };
#else
        void *h = dlopen("libnvidia-ml.so.1", RTLD_NOW); if (!h) h = dlopen("libnvidia-ml.so", RTLD_NOW);
        if (!h) return;
        auto sym = [&](const char *n) { return dlsym(h, n); };
#endif
        Init = (int (*)())sym("nvmlInit_v2");
        ErrorString = (const char *(*)(int))sym("nvmlErrorString");
        ByBus = (int (*)(const char *, Dev *))sym("nvmlDeviceGetHandleByPciBusId_v2");
        PlGet = (int (*)(Dev, unsigned *))sym("nvmlDeviceGetPowerManagementLimit");
        PlSet = (int (*)(Dev, unsigned))sym("nvmlDeviceSetPowerManagementLimit");
        PlRange = (int (*)(Dev, unsigned *, unsigned *))sym("nvmlDeviceGetPowerManagementLimitConstraints");
        LockGpu = (int (*)(Dev, unsigned, unsigned))sym("nvmlDeviceSetGpuLockedClocks");
        UnlockGpu = (int (*)(Dev))sym("nvmlDeviceResetGpuLockedClocks");
        LockMem = (int (*)(Dev, unsigned, unsigned))sym("nvmlDeviceSetMemoryLockedClocks");
        UnlockMem = (int (*)(Dev))sym("nvmlDeviceResetMemoryLockedClocks");
        OffGet = (int (*)(Dev, ClockOffset *))sym("nvmlDeviceGetClockOffsets");
        OffSet = (int (*)(Dev, ClockOffset *))sym("nvmlDeviceSetClockOffsets");
        NumFans = (int (*)(Dev, unsigned *))sym("nvmlDeviceGetNumFans");
        FanRange = (int (*)(Dev, unsigned *, unsigned *))sym("nvmlDeviceGetMinMaxFanSpeed");
        FanSet = (int (*)(Dev, unsigned, unsigned))sym("nvmlDeviceSetFanSpeed_v2");
        FanDefault = (int (*)(Dev, unsigned))sym("nvmlDeviceSetDefaultFanSpeed_v2");
        loaded = Init && ByBus && Init() == 0;
    });
    return loaded;
}
static std::string why(int rc) {
    const std::string text = ErrorString ? ErrorString(rc) : "error " + std::to_string(rc);
    return rc == 4 /* NVML_ERROR_NO_PERMISSION */ ? text + " (needs root)" : text;
}
}  // namespace nv

// What was changed on one GPU, so it can be put back.
struct Applied {
    std::string bus, tag;
    bool nvidia = false;
    nv::Dev dev = nullptr;
    bool plimit = false; unsigned plimit_before = 0;
    bool gpu_lock = false, mem_lock = false;
    bool core_off = false; int core_off_before = 0;
    bool mem_off = false; int mem_off_before = 0;
    unsigned fans = 0;
    std::string amd_hwmon; bool amd_cap = false; std::string amd_cap_before; bool amd_fan = false; std::string amd_fan_mode_before;
};
static std::mutex g_mu;
static std::vector<Applied> g_applied;
static std::atomic<bool> g_restored{false};
static std::atomic<int> g_invalid{0};
static Log g_log;

static bool nv_offset(nv::Dev d, unsigned type, int value, int &before, std::string &note) {
    if (!nv::OffGet || !nv::OffSet) { note = "this driver has no clock offset control"; return false; }
    nv::ClockOffset o{}; o.version = (unsigned)sizeof o | (1u << 24); o.type = type; o.pstate = 0;
    int rc = nv::OffGet(d, &o);
    if (rc) { note = nv::why(rc); return false; }
    if (value < o.min || value > o.max) { note = "outside the card's range " + std::to_string(o.min) + ".." + std::to_string(o.max) + " MHz"; return false; }
    before = o.offset;
    nv::ClockOffset s{}; s.version = o.version; s.type = type; s.pstate = 0; s.offset = value;
    rc = nv::OffSet(d, &s);
    if (rc) { note = nv::why(rc); return false; }
    return true;
}
#ifndef _WIN32
static bool write_text(const std::string &path, const std::string &text) { std::ofstream f(path); f << text; f.flush(); return (bool)f; }
static bool read_text(const std::string &path, std::string &text) { std::ifstream f(path); return (bool)std::getline(f, text); }
static const char *refused() { return geteuid() == 0 ? "the driver refused it for this card" : "the system refused it (needs root)"; }
static std::string amd_hwmon_dir(const std::string &bus) {
    const std::string dir = "/sys/bus/pci/devices/" + bus + "/hwmon"; std::string hw;
    if (DIR *d = opendir(dir.c_str())) { while (dirent *e = readdir(d)) if (e->d_name[0] != '.') { hw = dir + "/" + e->d_name; break; } closedir(d); }
    return hw;
}
#endif

// Tries every requested setting on the GPU at PCI address `bus` (index `gpu` in the selected list).
static void apply_one(const std::string &bus, const std::string &tag, size_t gpu, const Settings &s) {
    Applied a; a.bus = bus; a.tag = tag;
    auto say = [&](const std::string &what, bool ok, const std::string &note) {
        if (g_log) g_log(tag + ": " + what + (ok ? " set" : " not applied") + (note.empty() ? "" : (ok ? " (" : ": ") + note + (ok ? ")" : "")));
    };
    nv::Dev d = nullptr;
    const bool nvidia = nv::load() && nv::ByBus(bus.c_str(), &d) == 0;
    if (nvidia) {
        a.nvidia = true; a.dev = d;
        if (int w = s.plimit.at(gpu); w != UNSET) {
            unsigned lo = 0, hi = 0, cur = 0; std::string note; bool ok = false;
            if (!nv::PlSet || !nv::PlGet || !nv::PlRange) note = "this driver has no power limit control";
            else if (int rc = nv::PlRange(d, &lo, &hi)) note = nv::why(rc);
            else if (w < (int)(lo / 1000) || w > (int)(hi / 1000)) note = "outside the card's range " + std::to_string(lo / 1000) + ".." + std::to_string(hi / 1000) + " W";
            else if (int rc2 = nv::PlGet(d, &cur)) note = nv::why(rc2);
            else if (int rc3 = nv::PlSet(d, (unsigned)w * 1000)) note = nv::why(rc3);
            else { ok = true; a.plimit = true; a.plimit_before = cur; note = "was " + std::to_string(cur / 1000) + " W"; }
            say("power limit " + std::to_string(w) + " W", ok, note);
        }
        if (int mhz = s.lock_cclock.at(gpu); mhz != UNSET) {
            std::string note; bool ok = false;
            if (!nv::LockGpu || mhz <= 0) note = "this driver has no core clock lock";
            else if (int rc = nv::LockGpu(d, (unsigned)mhz, (unsigned)mhz)) note = nv::why(rc);
            else { ok = true; a.gpu_lock = true; }
            say("core clock lock " + std::to_string(mhz) + " MHz", ok, note);
        }
        if (int mhz = s.mem_clock.at(gpu); mhz != UNSET) {
            std::string note; bool ok = false;
            if (!nv::LockMem || mhz <= 0) note = "this driver has no memory clock lock";
            else if (int rc = nv::LockMem(d, (unsigned)mhz, (unsigned)mhz)) note = nv::why(rc);
            else { ok = true; a.mem_lock = true; }
            say("memory clock lock " + std::to_string(mhz) + " MHz", ok, note);
        }
        if (int off = s.core_offset.at(gpu); off != UNSET) {
            std::string note; const bool ok = nv_offset(d, 0 /* graphics */, off, a.core_off_before, note);
            a.core_off = ok; say("core clock offset " + std::to_string(off) + " MHz", ok, note);
        }
        if (int off = s.mem_offset.at(gpu); off != UNSET) {
            std::string note; const bool ok = nv_offset(d, 2 /* memory */, off, a.mem_off_before, note);
            a.mem_off = ok; say("memory clock offset " + std::to_string(off) + " MHz", ok, note);
        }
        if (int pct = s.fan.at(gpu); pct != UNSET) {
            unsigned n = 0, lo = 0, hi = 100; std::string note; bool ok = false;
            if (!nv::FanSet || !nv::NumFans || nv::NumFans(d, &n) != 0 || n == 0) note = "this card has no controllable fan";
            else {
                if (nv::FanRange) nv::FanRange(d, &lo, &hi);
                if (pct < (int)lo || pct > (int)hi) note = "outside the card's range " + std::to_string(lo) + ".." + std::to_string(hi) + " %";
                else {
                    int rc = 0;
                    for (unsigned f = 0; f < n && !rc; ++f) rc = nv::FanSet(d, f, (unsigned)pct);
                    if (rc) note = nv::why(rc); else { ok = true; a.fans = n; }
                }
            }
            say("fan " + std::to_string(pct) + " %", ok, note);
        }
    } else {
#ifndef _WIN32
        // AMD (amdgpu sysfs): power cap and fan. Clock and voltage controls need the kernel's
        // overdrive interface and are not handled here.
        a.amd_hwmon = amd_hwmon_dir(bus);
        const bool amd = !a.amd_hwmon.empty();
        if (int w = s.plimit.at(gpu); w != UNSET) {
            std::string lo, hi, cur, note; bool ok = false;
            if (!amd || !read_text(a.amd_hwmon + "/power1_cap", cur)) note = "no power limit control found for this card";
            else {
                read_text(a.amd_hwmon + "/power1_cap_min", lo); read_text(a.amd_hwmon + "/power1_cap_max", hi);
                const long long uw = (long long)w * 1000000, l = lo.empty() ? 0 : atoll(lo.c_str()), h = hi.empty() ? 0 : atoll(hi.c_str());
                if ((l && uw < l) || (h && uw > h)) note = "outside the card's range " + std::to_string(l / 1000000) + ".." + std::to_string(h / 1000000) + " W";
                else if (!write_text(a.amd_hwmon + "/power1_cap", std::to_string(uw))) note = refused();
                else { ok = true; a.amd_cap = true; a.amd_cap_before = cur; note = "was " + std::to_string(atoll(cur.c_str()) / 1000000) + " W"; }
            }
            say("power limit " + std::to_string(w) + " W", ok, note);
        }
        if (int pct = s.fan.at(gpu); pct != UNSET) {
            std::string mode, note; bool ok = false;
            if (!amd || !read_text(a.amd_hwmon + "/pwm1_enable", mode)) note = "no fan control found for this card";
            else if (pct < 0 || pct > 100) note = "outside 0..100 %";
            else if (!write_text(a.amd_hwmon + "/pwm1_enable", "1") || !write_text(a.amd_hwmon + "/pwm1", std::to_string((pct * 255 + 50) / 100))) note = refused();
            else { ok = true; a.amd_fan = true; a.amd_fan_mode_before = mode; }
            say("fan " + std::to_string(pct) + " %", ok, note);
        }
        for (const auto &opt : {std::make_pair(&s.lock_cclock, "core clock lock"), std::make_pair(&s.core_offset, "core clock offset"),
                                std::make_pair(&s.mem_clock, "memory clock lock"), std::make_pair(&s.mem_offset, "memory clock offset")})
            if (opt.first->at(gpu) != UNSET) say(opt.second, false, "not available for this card in this version");
#else
        if (s.any()) say("tuning", false, "no supported control interface found for this card");
#endif
    }
    std::lock_guard<std::mutex> l(g_mu);
    g_applied.push_back(a);
}

static void restore_one(Applied &a, bool offsets_only) {
    if (a.nvidia) {
        if (a.core_off) { nv::ClockOffset s{}; s.version = (unsigned)sizeof s | (1u << 24); s.type = 0; s.offset = a.core_off_before; nv::OffSet(a.dev, &s); a.core_off = false; }
        if (offsets_only) return;
        if (a.mem_off) { nv::ClockOffset s{}; s.version = (unsigned)sizeof s | (1u << 24); s.type = 2; s.offset = a.mem_off_before; nv::OffSet(a.dev, &s); a.mem_off = false; }
        if (a.gpu_lock && nv::UnlockGpu) { nv::UnlockGpu(a.dev); a.gpu_lock = false; }
        if (a.mem_lock && nv::UnlockMem) { nv::UnlockMem(a.dev); a.mem_lock = false; }
        if (a.plimit) { nv::PlSet(a.dev, a.plimit_before); a.plimit = false; }
        if (a.fans && nv::FanDefault) { for (unsigned f = 0; f < a.fans; ++f) nv::FanDefault(a.dev, f); a.fans = 0; }
    }
#ifndef _WIN32
    else if (!offsets_only) {
        if (a.amd_cap) { write_text(a.amd_hwmon + "/power1_cap", a.amd_cap_before); a.amd_cap = false; }
        if (a.amd_fan) { write_text(a.amd_hwmon + "/pwm1_enable", a.amd_fan_mode_before.empty() ? "2" : a.amd_fan_mode_before); a.amd_fan = false; }
    }
#endif
}
// Puts back everything this process changed. Safe to call more than once.
static void restore_all() {
    if (g_restored.exchange(true)) return;
    std::lock_guard<std::mutex> l(g_mu);
    for (auto &a : g_applied) restore_one(a, false);
}
// A result failed the miner's CPU check. With a core clock offset in force the third one takes
// every offset back; mining continues at the card's own curve.
static void note_invalid() {
    if (g_invalid.fetch_add(1) + 1 != 3) return;
    bool any = false;
    { std::lock_guard<std::mutex> l(g_mu); for (auto &a : g_applied) if (a.core_off) { restore_one(a, true); any = true; } }
    if (any && g_log) g_log("GPU tuning: three results failed the CPU check; the core clock offset was taken back on every GPU");
}

static std::function<void()> g_finish;
#ifndef _WIN32
static int g_pipe[2] = {-1, -1};
#else
static BOOL WINAPI on_console(DWORD) { restore_all(); return FALSE; }
#endif
// For the miner's interrupt handler. True: tuning is in force and a helper thread now restores the
// cards and then runs the miner's own exit; the handler must simply return. False: nothing to do.
static bool hand_over() {
#ifndef _WIN32
    if (g_pipe[1] < 0) return false;
    const char b = 1; const ssize_t r = write(g_pipe[1], &b, 1); (void)r;
    return true;
#else
    restore_all(); return false;
#endif
}
// Applies `s` to the GPUs at the given PCI addresses (in the order of the selected GPUs). Never
// fails: each setting that cannot be applied is reported through `log`. `finish` is what the
// miner does when it is interrupted (final line and exit); it runs after the cards are restored.
static void apply_all(const std::vector<std::pair<std::string, std::string>> &gpus /* bus, tag */, const Settings &s, Log log,
                      std::function<void()> finish) {
    if (!s.any()) return;
    g_log = log;
    for (size_t i = 0; i < gpus.size(); ++i) apply_one(gpus[i].first, gpus[i].second, i, s);
    bool changed = false;
    { std::lock_guard<std::mutex> l(g_mu); for (auto &a : g_applied) changed = changed || a.plimit || a.gpu_lock || a.mem_lock || a.core_off || a.mem_off || a.fans || a.amd_cap || a.amd_fan; }
    if (!changed) return;
    atexit(restore_all);
    g_finish = finish;
#ifndef _WIN32
    if (pipe(g_pipe) == 0) {
        std::thread([] {
            char b = 0;
            while (read(g_pipe[0], &b, 1) != 1) {}
            restore_all();
            if (g_finish) g_finish();
            _exit(0);
        }).detach();
    } else g_pipe[0] = g_pipe[1] = -1;
#else
    SetConsoleCtrlHandler(on_console, TRUE);
#endif
    if (log) log("GPU tuning: the previous settings return when the miner exits");
}
}  // namespace pxtune

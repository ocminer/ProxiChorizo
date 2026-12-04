// ProxiChorizo License 1.0; see LICENSE.
// The stats API without a GPU: ccminer's text protocol (-b), the HTTP JSON, the mmpOS line and the
// -b / --api-bind value forms. Run after `cd opencl && python3 gen_host.py`;
// compile with g++ -std=c++17 -pthread tests/api_ccminer_test.cpp -ldl.
#include <stdint.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <cctype>
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <random>
#include <fstream>
#include <sstream>
#include <map>
#include <cmath>
#include <cerrno>
#include <ctime>
#include <condition_variable>
#include <cassert>
#include "../txid_blake2b.h"
#include "../px_tune.h"   // host_common.inc reports wrong results to the tuning module
#include "../opencl/host_common.inc"

static int g_port = 0;
// one request as a ccminer client makes it: connect, send, read until the miner closes
static std::string ask(const std::string &req) {
    sock_t fd = socket(AF_INET, SOCK_STREAM, 0); assert(fd != SOCK_INVALID);
    sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_port = htons((unsigned short)g_port);
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    assert(connect(fd, (sockaddr *)&a, sizeof a) == 0);
    if (!req.empty()) send(fd, req.data(), (int)req.size(), MSG_NOSIGNAL);
    std::string out; char b[4096];
    for (;;) { ssize_t n = recv(fd, b, sizeof b, 0); if (n <= 0) break; out.append(b, (size_t)n); }
    sock_close(fd); return out;
}
// "A=1;B=2|" -> {A:1, B:2}; every record must end with '|', every field must be KEY=value
static std::vector<std::map<std::string, std::string>> records(std::string s) {
    assert(!s.empty() && s.back() == '\0'); s.pop_back();          // ccminer sends the terminating NUL
    assert(!s.empty() && s.back() == '|');
    std::vector<std::map<std::string, std::string>> out; size_t p = 0;
    while (p < s.size()) {
        size_t e = s.find('|', p); assert(e != std::string::npos);
        std::map<std::string, std::string> m; std::string rec = s.substr(p, e - p); size_t q = 0;
        while (q < rec.size()) {
            size_t f = rec.find(';', q); if (f == std::string::npos) f = rec.size();
            std::string kv = rec.substr(q, f - q); size_t eq = kv.find('='); assert(eq != std::string::npos && eq > 0);
            assert(!m.count(kv.substr(0, eq))); m[kv.substr(0, eq)] = kv.substr(eq + 1); q = f + 1;
        }
        out.push_back(m); p = e + 1;
    }
    return out;
}
static bool has_all(const std::map<std::string, std::string> &m, const char *keys) {
    std::stringstream ss(keys); std::string k;
    while (std::getline(ss, k, ',')) if (!m.count(k)) { fprintf(stderr, "missing field %s\n", k.c_str()); return false; }
    return true;
}

int main() {
#ifdef _WIN32
    WSADATA w; WSAStartup(MAKEWORD(2, 2), &w);
#endif
    // -b value forms
    auto norm = [](std::string v) { bool ok = api_bind_normalize(v); return ok ? v : std::string("ERR"); };
    assert(norm("") == "" && norm("0") == "");
    assert(norm("4068") == "127.0.0.1:4068" && norm("127.0.0.1:4078") == "127.0.0.1:4078");
    assert(norm("0.0.0.0:4078") == "0.0.0.0:4078" && norm(":4078") == ":4078");
    assert(norm("203.0.113.5") == "203.0.113.5:4068");
    assert(norm("70000") == "ERR" && norm("localhost:4068") == "ERR" && norm("1.2.3.4:x") == "ERR" && norm("1.2.3.4:0") == "ERR" && norm("abc") == "ERR");

    Shared sh; parse_url("stratum+ssl://proxi.example.org:3356", sh.url);
    sh.user = "addr1.rig;evil|name=x"; sh.name = "rig"; sh.last_txid = true;
    sh.shares = 40; sh.solutions = 2; sh.rejected = 3; sh.stale = 1;
    sh.job.id = 17; sh.job.k = 38; sh.job.slot = 123456; sh.job.txid = true; sh.job.jid = "a1b2";
    Shared::GpuStat g0; g0.dev = 0; g0.ordinal = 0; g0.name = "NVIDIA GeForce RTX 5090"; g0.bus = "0000:0a:00.0"; g0.bus_num = 10;
    g0.rate = 21.9375e9; g0.sens.temp = 61; g0.sens.fan = 55; g0.sens.power = 575.2; g0.sens.clock = 2700; g0.sens.mem_clock = 15000; g0.accepted = 30; g0.rejected = 2;
    Shared::GpuStat g1; g1.dev = 2; g1.ordinal = 1; g1.name = "Radeon; RX|7900=XTX"; g1.bus = "0000:03:00.0"; g1.bus_num = 3;
    g1.rate = 7.2855e9; g1.accepted = 12; g1.rejected = 1; g1.paused = true;     // no sensors: every reading -1
    sh.gpus = {g0, g1};

    // a free port, then the real server thread
    { sock_t s = socket(AF_INET, SOCK_STREAM, 0); sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET; inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
      assert(bind(s, (sockaddr *)&a, sizeof a) == 0); socklen_t l = sizeof a; getsockname(s, (sockaddr *)&a, &l); g_port = ntohs(a.sin_port); sock_close(s); }
    sh.api_bind = "127.0.0.1:" + std::to_string(g_port);
    std::thread th(api_server, std::ref(sh));
    for (int i = 0; i < 100; i++) { sock_t fd = socket(AF_INET, SOCK_STREAM, 0); sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_port = htons((unsigned short)g_port);
        inet_pton(AF_INET, "127.0.0.1", &a.sin_addr); bool up = connect(fd, (sockaddr *)&a, sizeof a) == 0;
        if (up) { send(fd, "help", 4, MSG_NOSIGNAL); char b[64]; while (recv(fd, b, sizeof b, 0) > 0) {} } sock_close(fd); if (up) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(20)); }

    // summary: with and without the trailing '|', with a newline (echo summary | nc)
    for (const char *req : {"summary", "summary|", "summary\n", "summary|\r\n"}) {
        auto r = records(ask(req)); assert(r.size() == 1); auto &m = r[0];
        assert(has_all(m, "NAME,VER,API,ALGO,GPUS,KHS,SOLV,ACC,REJ,ACCMN,DIFF,NETKHS,POOLS,WAIT,UPTIME,TS"));
        assert(m["NAME"] == "ProxiChorizo" && m["VER"] == PX_VERSION && m["API"] == "1.9" && m["ALGO"] == "txid-blake2b");
        assert(m["GPUS"] == "1");                                   // the paused card is not active
        assert(m["KHS"] == "29223000.00");                          // (21.9375 + 7.2855) GH/s in kH/s
        assert(m["SOLV"] == "2" && m["ACC"] == "42" && m["REJ"] == "3" && m["POOLS"] == "1" && m["DIFF"] == "38.000000");
        assert(std::llabs(atoll(m["TS"].c_str()) - (long long)time(nullptr)) < 5);
    }
    // threads: one record per GPU, ccminer's field order and units
    {
        std::string raw = ask("threads|");
        assert(raw.rfind("GPU=0;BUS=10;CARD=NVIDIA GeForce RTX 5090;TEMP=61.0;POWER=575200;FAN=55;RPM=0;FREQ=0;MEMFREQ=0;GPUF=2700;MEMF=15000;"
                         "KHS=21937500.00;KHW=38138.90821;PLIM=0;ACC=30;REJ=2;HWF=0;I=0.0;THR=0|", 0) == 0);
        auto r = records(raw); assert(r.size() == 2);
        for (auto &m : r) assert(has_all(m, "GPU,BUS,CARD,TEMP,POWER,FAN,RPM,FREQ,MEMFREQ,GPUF,MEMF,KHS,KHW,PLIM,ACC,REJ,HWF,I,THR"));
        auto &m = r[1];
        assert(m["GPU"] == "2" && m["BUS"] == "3" && m["CARD"] == "Radeon  RX 7900 XTX");   // ; | = cannot break the format
        assert(m["TEMP"] == "0.0" && m["POWER"] == "0" && m["FAN"] == "0" && m["KHS"] == "7285500.00" && m["KHW"] == "0.00000" && m["ACC"] == "12");
    }
    // pool
    {
        auto r = records(ask("pool")); assert(r.size() == 1); auto &m = r[0];
        assert(has_all(m, "POOL,ALGO,URL,USER,SOLV,ACC,REJ,STALE,H,JOB,DIFF,BEST,N2SZ,N2,PING,DISCO,WAIT,UPTIME,LAST"));
        assert(m["POOL"] == "proxi.example.org:3356" && m["URL"] == "stratum+ssl://proxi.example.org:3356");
        assert(m["USER"] == "addr1.rig evil name x" && m["STALE"] == "1" && m["H"] == "123456" && m["JOB"] == "a1b2" && m["ACC"] == "42");
    }
    assert(ask("help") == std::string("summary\nthreads\npool\nhelp\n|") + '\0');
    // read-only: control and unknown commands get no answer at all
    for (const char *req : {"quit", "seturl|stratum+tcp://x:1", "switchpool|1", "nonsense", "|", "\n"}) assert(ask(req).empty());

    // HTTP: the JSON API and the mmpOS line are unchanged, the ccminer lines are also reachable as text
    auto body = [](const std::string &resp) { size_t p = resp.find("\r\n\r\n"); assert(resp.rfind("HTTP/1.1 200 OK\r\n", 0) == 0 && p != std::string::npos); return resp.substr(p + 4); };
    for (const char *path : {"/", "/stats", "/anything"}) {
        std::string resp = ask(std::string("GET ") + path + " HTTP/1.1\r\nHost: x\r\n\r\n"), j = body(resp);
        assert(resp.find("Content-Type: application/json") != std::string::npos);
        assert(j.rfind("{\"miner\":\"ProxiChorizo\",\"version\":\"" PX_VERSION "\"", 0) == 0 && j.back() == '}');
        assert(j.find("\"hashrate\":29223000000,") != std::string::npos && j.find("\"hashrate_units\":\"hs\"") != std::string::npos);
        assert(j.find("\"accepted\":42,\"rejected\":3,\"stale\":1") != std::string::npos && j.find("\"status\":\"paused\"") != std::string::npos);
    }
    {
        std::string j = body(ask("GET /mmpos HTTP/1.1\r\n\r\n"));
        assert(j.rfind("{\"busid\":[10,3],\"hash\":[21937500000,7285500000],\"units\":\"hs\"", 0) == 0 && j.find("\"miner_name\":\"ProxiChorizo\"") != std::string::npos);
    }
    {
        std::string resp = ask("GET /summary HTTP/1.1\r\n\r\n"), t = body(resp);
        assert(resp.find("Content-Type: text/plain") != std::string::npos && t.rfind("NAME=ProxiChorizo;VER=", 0) == 0 && t.back() == '|');
        assert(body(ask("GET /threads HTTP/1.1\r\n\r\n")).rfind("GPU=0;BUS=10;", 0) == 0);
        assert(body(ask("GET /pool/0 HTTP/1.1\r\n\r\n")).rfind("POOL=proxi.example.org:3356;", 0) == 0);
    }
    sh.stop = true; ask("help"); th.join();
    printf("api_ccminer_test: all checks passed\n");
    return 0;
}

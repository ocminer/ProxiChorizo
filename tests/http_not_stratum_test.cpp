// ProxiChorizo License 1.0; see LICENSE.
// The HTTP job poll against a port that does not speak HTTP (a stratum pool given without stratum+tcp://):
// the error must say so instead of "malformed response". No GPU. Run after `cd opencl && python3 gen_host.py`;
// compile with g++ -std=c++17 -pthread tests/http_not_stratum_test.cpp -ldl.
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
#include "../px_tune.h"
#include "../opencl/host_common.inc"

// a one-connection server on a free loopback port: reads the request, sends `answer`, closes
static int serve_once(const std::string &answer, std::thread &t) {
    sock_t ls = socket(AF_INET, SOCK_STREAM, 0); assert(ls != SOCK_INVALID);
    sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_port = 0; inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    assert(bind(ls, (sockaddr *)&a, sizeof a) == 0 && listen(ls, 1) == 0);
    socklen_t al = sizeof a; assert(getsockname(ls, (sockaddr *)&a, &al) == 0);
    t = std::thread([ls, answer] {
        sock_t c = accept(ls, nullptr, nullptr); assert(c != SOCK_INVALID);
        char b[4096]; std::string req;
        while (req.find("\r\n\r\n") == std::string::npos) { ssize_t n = recv(c, b, sizeof b, 0); if (n <= 0) break; req.append(b, (size_t)n); }
        if (!answer.empty()) send(c, answer.data(), (int)answer.size(), MSG_NOSIGNAL);
        sock_close(c); sock_close(ls);
    });
    return ntohs(a.sin_port);
}
static HttpResp poll(const std::string &answer) {
    std::thread t; Url u; u.host = "127.0.0.1"; u.port = serve_once(answer, t);
    HttpResp r = http_do(u, "GET", "/seeker/job?after=0&wait=5000&worker=Rig1", "", "token", 5);
    t.join(); return r;
}

int main() {
#ifdef _WIN32
    WSADATA w; WSAStartup(MAKEWORD(2, 2), &w);
#endif
    // a stratum server: one JSON line for the line it could not parse, or nothing at all before it closes
    for (std::string answer : {std::string("{\"id\":null,\"result\":null,\"error\":[20,\"parse error\",null]}\n"), std::string()}) {
        HttpResp r = poll(answer);
        printf("answer %-9s -> %s\n", answer.empty() ? "(closed)" : "JSON line", r.err.c_str());
        assert(r.err.find("not an HTTP job server") != std::string::npos && r.err.find("stratum+tcp://127.0.0.1:") != std::string::npos);
        assert(r.err.find("malformed response") == std::string::npos);
    }
    // a truncated HTTP answer is still "malformed response"; a complete one is parsed
    assert(poll("HTTP/1.1 200 OK\r\nContent-Le").err == "malformed response");
    HttpResp ok = poll("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
    assert(ok.err.empty() && ok.status == 200 && ok.body == "{}");
    // the URL forms: HOST:PORT alone is the HTTP job server, stratum needs its scheme
    Url a, b; assert(parse_url("proxi.suprnova.cc:3355", a) && !a.stratum && a.port == 3355);
    assert(parse_url("stratum+tcp://proxi.suprnova.cc:3355", b) && b.stratum && !b.tls && b.port == 3355);
    puts("PASS: non-HTTP answer names the stratum URL; truncated and complete HTTP answers unchanged");
    return 0;
}

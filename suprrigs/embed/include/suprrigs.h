/* SuprRigs link for miners written in C or C++ (static library libsuprrigs_embed.a / suprrigs_embed.lib).
 *
 * Report only:   suprrigs_report_start(...) once, then suprrigs_report(json) every two seconds.
 * Master control (--allow-master-control): call suprrigs_supervise(...) early in main() unless
 *   suprrigs_is_child() is 1. It runs this program again as a child, keeps the link to the master,
 *   starts / stops / restarts the child for the paired master and returns the exit code to use.
 *   The child calls suprrigs_report_start / suprrigs_report as in report-only mode.
 *
 * The readings are one JSON object: {"active":true,"state":"mining","algo":"prox","pool":"host:port",
 *  "worker":"rig1","uptime_s":12,"hashrate":1.0e9,"accepted":1,"rejected":0,"stale":0,
 *  "cards":[{"index":0,"bus":"01:00.0","name":"...","vendor":"NVIDIA","algo":"prox","hashrate":1.0e9,
 *            "accepted":1,"rejected":0,"temp":60,"mem_temp":70,"fan":50,"power":300.0,"core_mhz":2500,"mem_mhz":7000,"fault":""}]}
 * Fields may be left out. Never put the wallet or login into it. */
#ifndef SUPRRIGS_H
#define SUPRRIGS_H
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *miner;      /* name shown on the dashboard, e.g. "ProxiChorizo" */
    const char *version;
    const char *host;       /* --suprrigs-host HOST[:PORT], or NULL to look for a master on the network */
    int discover;           /* 0 with --no-discover */
    int relearn;            /* 1 with --master-relearn */
} suprrigs_opts;

/* The option names this miner takes for a job from the master; NULL or "" where it has none. */
typedef struct {
    const char *algo, *pool, *user, *pass;
    /* Comma-separated options (each followed by a value) to leave out when the master names the coin. */
    const char *replace;
} suprrigs_job_opts;

int  suprrigs_is_child(void);
void suprrigs_report_start(const suprrigs_opts *o);
void suprrigs_report(const char *telemetry_json);
int  suprrigs_supervise(const suprrigs_opts *o, const suprrigs_job_opts *j, int idle, int has_own, int argc, char **argv);

#ifdef __cplusplus
}
#endif
#endif

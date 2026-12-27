#!/usr/bin/env python3
"""Exercise packaged launcher arguments with a CPU-only executable stub."""
import json
import os
import pathlib
import shutil
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
count = 0
with tempfile.TemporaryDirectory(prefix="proxichorizo-launchers-") as temp:
    base = pathlib.Path(temp)
    for launcher in ["hiveos/h-run.sh", "mmpos/mmpos-run.sh", "smos/smos-run.sh", "mmpos/mmp-launch.sh"]:
        for backend in ["cuda", "cl"]:
            for override in (["default", "groups", "no-autotune", "extra-no-autotune"] if launcher.startswith("hiveos") else ["default"]):
                work = base / str(count)
                work.mkdir()
                shutil.copy2(ROOT / launcher, work / pathlib.Path(launcher).name)
                capture = work / "arguments.json"
                stub = '#!/usr/bin/env python3\nimport json,os,sys\nwith open(os.environ["PX_TEST_CAPTURE"],"w") as f:json.dump(sys.argv,f)\n'
                for name in ["proxichorizo", "proxichorizo-cl"]:
                    (work / name).write_text(stub)
                    (work / name).chmod(0o755)
                (work / "h-manifest.conf").write_text('CUSTOM_CONFIG_FILENAME="' + str(work / "unused.conf") + '"\nCUSTOM_LOG_BASENAME="' + str(work / "miner") + '"\n')
                (work / "mmp-external.conf").write_text("CUSTOM_API_PORT=4078\n")
                env = dict(os.environ)
                for name in ["SEED", "PASSWORD", "VARIANT", "THREADS", "ITERS", "MINER_GROUPS", "EXTRA_ARGS", "DEVICES", "AUTOTUNE"]:
                    env.pop(name, None)
                env.update(POOL_URL="http://example.invalid:8100", TOKEN="test", KEY_FILE="unused.key", MINER=backend, PX_TEST_CAPTURE=str(capture))
                if override == "groups":
                    env["MINER_GROUPS"] = "123"
                elif override == "no-autotune":
                    env["AUTOTUNE"] = "0"
                elif override == "extra-no-autotune":
                    env["EXTRA_ARGS"] = "--no-autotune"
                cmd = ["bash", str(work / pathlib.Path(launcher).name)]
                if launcher.endswith("mmp-launch.sh"):
                    cmd += ["--pool", "http://example.invalid:8100", "--user", "unit-test-credential", "--password", "unit-test-seed"]
                result = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
                argv = json.loads(capture.read_text())
                assert pathlib.Path(argv[0]).name == ("proxichorizo-cl" if backend == "cl" else "proxichorizo")
                assert "--groups" not in argv, "Bash GROUPS must not override GPU defaults"
                if override == "groups":
                    assert argv[argv.index("--blocks") + 1] == "123"
                else:
                    assert "--blocks" not in argv
                assert ("--no-autotune" in argv) == (override in ["no-autotune", "extra-no-autotune"])
                assert "unit-test-credential" not in result.stdout and "unit-test-seed" not in result.stdout
                count += 1
    # The flight sheet of a 2.1.5 report: pool as HOST:PORT without a scheme and "X" as the password. It must reach
    # the miner as a stratum URL (http:// polls a stratum port and never gets a job) and without a seed.
    for launcher in ["hiveos/h-run.sh", "mmpos/mmpos-run.sh", "smos/smos-run.sh", "mmpos/mmp-launch.sh"]:
        for url, seed, want_url, want_seed in [("proxi.example.invalid:3355", "X", "stratum+tcp://proxi.example.invalid:3355", None),
                                               ("http://127.0.0.1:8100", "x", "http://127.0.0.1:8100", None),
                                               ("stratum+ssl://proxi.example.invalid:3356", "ab" * 32, "stratum+ssl://proxi.example.invalid:3356", "ab" * 32)]:
            work = base / str(count)
            work.mkdir()
            shutil.copy2(ROOT / launcher, work / pathlib.Path(launcher).name)
            capture = work / "arguments.json"
            (work / "proxichorizo").write_text(stub)
            (work / "proxichorizo").chmod(0o755)
            (work / "h-manifest.conf").write_text('CUSTOM_CONFIG_FILENAME="' + str(work / "unused.conf") + '"\nCUSTOM_LOG_BASENAME="' + str(work / "miner") + '"\n')
            (work / "mmp-external.conf").write_text("CUSTOM_API_PORT=4078\n")
            env = dict(os.environ)
            for name in ["PASSWORD", "POOL", "WALLET", "KEY_FILE", "VARIANT", "THREADS", "ITERS", "MINER_GROUPS", "EXTRA_ARGS", "DEVICES", "AUTOTUNE"]:
                env.pop(name, None)
            env.update(POOL_URL=url, TOKEN="test", SEED=seed, MINER="cuda", PX_TEST_CAPTURE=str(capture))
            cmd = ["bash", str(work / pathlib.Path(launcher).name)]
            if launcher.endswith("mmp-launch.sh"):
                cmd += ["--pool", url, "--user", "test", "--password", seed]
            subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            argv = json.loads(capture.read_text())
            assert argv[argv.index("--proxi") + 1] == want_url, (launcher, argv)
            assert (argv[argv.index("--seed-hex") + 1] if "--seed-hex" in argv else None) == want_seed, (launcher, argv)
            count += 1
    # SuprRigs settings: idle needs neither pool nor wallet; the other settings map to their options.
    for launcher in ["hiveos/h-run.sh", "mmpos/mmpos-run.sh", "smos/smos-run.sh"]:
        for extra, want, absent in [(dict(IDLE="1"), ["--idle", "--allow-master-control"], ["--proxi", "--token", "--no-discover"]),
                                    (dict(POOL_URL="proxi.example.invalid:3355", TOKEN="test", MASTER_CONTROL="1", SUPRRIGS_HOST="10.0.0.5:8421"),
                                     ["--allow-master-control", "--suprrigs-host", "10.0.0.5:8421", "--proxi"], ["--idle"]),
                                    (dict(POOL_URL="proxi.example.invalid:3355", TOKEN="test", SUPRRIGS="0", MASTER_RELEARN="1"),
                                     ["--no-discover", "--master-relearn"], ["--idle", "--allow-master-control"]),
                                    (dict(POOL_URL="proxi.example.invalid:3355", TOKEN="test"), ["--proxi"],
                                     ["--idle", "--allow-master-control", "--no-discover", "--suprrigs-host", "--master-relearn"])]:
            work = base / str(count)
            work.mkdir()
            shutil.copy2(ROOT / launcher, work / pathlib.Path(launcher).name)
            capture = work / "arguments.json"
            (work / "proxichorizo").write_text(stub)
            (work / "proxichorizo").chmod(0o755)
            (work / "h-manifest.conf").write_text('CUSTOM_CONFIG_FILENAME="' + str(work / "unused.conf") + '"\nCUSTOM_LOG_BASENAME="' + str(work / "miner") + '"\n')
            env = dict(os.environ)
            for name in ["PASSWORD", "POOL", "WALLET", "KEY_FILE", "SEED", "POOL_URL", "TOKEN", "EXTRA_ARGS", "DEVICES", "IDLE", "MASTER_CONTROL",
                         "SUPRRIGS", "SUPRRIGS_HOST", "MASTER_RELEARN"]:
                env.pop(name, None)
            env.update(extra, MINER="cuda", PX_TEST_CAPTURE=str(capture))
            subprocess.run(["bash", str(work / pathlib.Path(launcher).name)], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            argv = json.loads(capture.read_text())
            assert all(x in argv for x in want) and not any(x in argv for x in absent), (launcher, extra, argv)
            count += 1
    work = base / str(count)
    work.mkdir()
    shutil.copy2(ROOT / "mmpos/mmp-launch.sh", work / "mmp-launch.sh")
    capture = work / "arguments.json"
    (work / "proxichorizo").write_text(stub)
    (work / "proxichorizo").chmod(0o755)
    (work / "mmp-external.conf").write_text("CUSTOM_API_PORT=4078\n")
    env = dict(os.environ, MINER="cuda", PX_TEST_CAPTURE=str(capture))
    subprocess.run(["bash", str(work / "mmp-launch.sh"), "--idle", "--allow-master-control"], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    argv = json.loads(capture.read_text())
    assert "--idle" in argv and "--allow-master-control" in argv and "--proxi" not in argv and "--token" not in argv, argv
    count += 1
print("Launcher regression:", count, "CPU-only cases passed")

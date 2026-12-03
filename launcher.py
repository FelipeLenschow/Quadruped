import os
import re
import sys
import time
import glob
import subprocess
import json
import platform
import signal
import socket
import tempfile
import urllib.request
import yaml
from datetime import datetime


TASKS_DIR = "IsaacLab_Tasks"
LAST_COMMAND_FILE = ".launcher_last_command.json"
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
# Off since c26be44 (control-loop performance); flip to run it beside the driver again.
START_REWARD_ESTIMATOR = False
RECORDING_LAUNCH_FILES = {"mujoco.launch.py", "gazebo.launch.py", "isaac_sim.launch.py",
                          "eval.launch.py", "sweep.launch.py"}
CONFIG_PATH = os.path.join(REPO_DIR, "src", "quadruped_bringup", "config", "config.yaml")

# Global Environment Detection
IS_DOCKER = os.path.exists("/.dockerenv")
IS_ROBOT = platform.machine().lower() in ["aarch64", "arm64"]

if IS_ROBOT:
    sys.path.insert(0, os.path.join(REPO_DIR, "src", "quadruped_common"))
    from quadruped_common import realtime
    realtime.avoid_reserved_core()
    # numpy's OpenBLAS starts a thread per core that spins between products: object_mapper took 144% of a core
    # for 36% of work, and its products of ~100k points ran 3x faster on one thread.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

def discovery_server_address():
    """The configured FastDDS discovery server address ("host:port")."""
    server = "10.42.0.1:11811"
    try:
        with open(CONFIG_PATH, "r") as f:
            net = (yaml.safe_load(f) or {}).get("network", {}) or {}
        server = str(net.get("discovery_server", server))
    except Exception:
        pass
    return server


def sdk_network_interface():
    """Interface the Unitree SDK binds to: the first of config.yaml's network.interface this computer has.

    Without it the SDK calls ChannelFactoryInitialize(networkInterface=None) and
    lets CycloneDDS pick. That was unambiguous while the robot only had eth0;
    now that it also has a wlan0 for the WiFi AP, picking the wrong one means
    the SDK never finds the robot's MCU on 192.168.123.x.
    """
    try:
        with open(CONFIG_PATH, "r") as f:
            net = (yaml.safe_load(f) or {}).get("network", {}) or {}
        names = net.get("interface") or []
        names = [names] if isinstance(names, str) else names
    except Exception:
        return None
    names = [str(n).strip() for n in names if str(n).strip()]
    for name in names:
        if os.path.exists(os.path.join("/sys/class/net", name)):
            return name
    return names[0] if names else None


def _discovery_server_running():
    """True if a fast-discovery-server process is running on THIS machine."""
    try:
        return subprocess.run(["pgrep", "-f", "fast-discovery-server"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=5).returncode == 0
    except Exception:
        return False


def resolve_discovery_server():
    """Return (server, local_ip) for the wireless path, or (None, None) for cable.

    The robot's WiFi AP drops multicast, so DDS discovery never completes over
    wireless even though ping is fine — `ros2 topic list` just comes back empty.
    A discovery server on the robot replaces multicast with unicast client/server.
    On cable multicast works, so this stays off there.

    config.yaml -> network.discovery_mode: auto (default) | on | off
    """
    server, mode = discovery_server_address(), "auto"
    try:
        with open(CONFIG_PATH, "r") as f:
            net = (yaml.safe_load(f) or {}).get("network", {}) or {}
        mode = str(net.get("discovery_mode", mode)).lower()
    except Exception:
        pass

    if mode == "off":
        return None, None

    # auto: only when this machine sits on the server's subnet, i.e. it joined the
    # robot's hotspot rather than the wired network. connect() on a UDP socket
    # sends nothing — it just resolves which local address the route would use.
    host, _, port = server.partition(":")
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(0.2)
        sock.connect((host, int(port or 11811)))
        local_ip = sock.getsockname()[0]
        sock.close()
    except Exception:
        return (server, None) if mode == "on" else (None, None)

    if mode == "on":
        return server, local_ip

    if local_ip == host:
        # This machine hosts the discovery server - the robot, which is also the
        # AP and therefore ALWAYS holds this address. Subnet checks cannot tell
        # WiFi from cable here, so ask the process table instead: the server
        # would be running locally. Running it is the operator's way of saying
        # "we are on wireless", which is exactly the intent we want to follow.
        return (server, local_ip) if _discovery_server_running() else (None, None)

    same_subnet = local_ip.rsplit(".", 1)[0] == host.rsplit(".", 1)[0]
    return (server, local_ip) if same_subnet else (None, None)


def write_fastdds_profile(local_ip, super_server=None):
    """Pin FastDDS to one interface; returns the profile path, or None.

    With super_server ("host:port"), the participant is also a SUPER_CLIENT of that discovery server: a normal
    client only hears of the topics it publishes or subscribes, so `ros2 topic list` and `ros2 bag record -a`
    find nothing. The robot's FastDDS (2.6.6) ignores ROS_SUPER_CLIENT; it reads this from XML only. A separate
    file, so the stack's nodes stay normal clients (a super client gets all of the graph's discovery traffic).

    Both machines are multi-homed (several wired subnets plus the robot's WiFi
    AP). A participant otherwise advertises every address it owns, the peer picks
    one that does not route, and data silently never arrives even though
    discovery succeeded and `ros2 topic info` shows the endpoints. Generated at
    runtime from the address that actually reaches the robot, so there is nothing
    machine-specific stored in the repo.
    """
    if not local_ip:
        return None
    path = os.path.join(tempfile.gettempdir(), "quadruped_fastdds_%s%s.xml"
                        % (local_ip.replace(".", "_"), "_super" if super_server else ""))
    discovery = ""
    if super_server:
        host, _, port = super_server.partition(":")
        # 44.53.<id>.5f.45.50.52.4f.53.49.4d.41 is the GUID prefix of `fast-discovery-server -i 0`.
        discovery = """
        <builtin>
          <discovery_config>
            <discoveryProtocol>SUPER_CLIENT</discoveryProtocol>
            <discoveryServersList>
              <RemoteServer prefix="44.53.00.5f.45.50.52.4f.53.49.4d.41">
                <metatrafficUnicastLocatorList>
                  <locator><udpv4><address>%s</address><port>%s</port></udpv4></locator>
                </metatrafficUnicastLocatorList>
              </RemoteServer>
            </discoveryServersList>
          </discovery_config>
        </builtin>""" % (host, port or 11811)
    xml = """<?xml version="1.0" encoding="UTF-8" ?>
<!-- Generated by launcher.py. Restricts FastDDS to %s. -->
<dds>
  <profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
    <transport_descriptors>
      <transport_descriptor>
        <transport_id>iface_udp</transport_id>
        <type>UDPv4</type>
        <interfaceWhiteList>
          <address>%s</address>
          <!-- Loopback is required or two participants on THIS machine cannot
               find each other - which breaks the robot, where the discovery
               server and the nodes both run locally. -->
          <address>127.0.0.1</address>
        </interfaceWhiteList>
        <!-- A lidar cloud is ~134 KB; with the 212 KB default the socket overflowed and best-effort readers
             (lidar_fan) lost whole clouds. The kernel caps this at net.core.rmem_max / wmem_max. -->
        <receiveBufferSize>8388608</receiveBufferSize>
        <sendBufferSize>8388608</sendBufferSize>
      </transport_descriptor>
    </transport_descriptors>
    <participant profile_name="iface_only" is_default_profile="true">
      <rtps>
        <userTransports><transport_id>iface_udp</transport_id></userTransports>
        <useBuiltinTransports>false</useBuiltinTransports>%s
      </rtps>
    </participant>
  </profiles>
</dds>
""" % (local_ip, local_ip, discovery)
    try:
        with open(path, "w") as f:
            f.write(xml)
        return path
    except Exception:
        return None


def ckpt_display_name(path):
    """Extract the run folder name from a full checkpoint path."""
    parts = path.replace("\\", "/").split("/")
    for i, p in enumerate(parts):
        if p == "checkpoints" and i > 0:
            return parts[i - 1]
    return os.path.join(*parts[-3:-1]) if len(parts) >= 3 else path

def save_last_command(data):
    try:
        with open(LAST_COMMAND_FILE, "w") as f:
            json.dump(data, f)
    except Exception:
        pass

def load_last_command():
    if os.path.exists(LAST_COMMAND_FILE):
        try:
            with open(LAST_COMMAND_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return None

def resolve_phase_launcher(all_phases, phase_name):
    import collections.abc
    import copy
    
    def deep_update(d, u):
        if not isinstance(d, collections.abc.Mapping):
            d = {}
        if not isinstance(u, collections.abc.Mapping):
            return d
        for k, v in u.items():
            if v is None:
                continue
            if isinstance(v, collections.abc.Mapping):
                target = d.get(k, {})
                if not isinstance(target, collections.abc.Mapping):
                    target = {}
                d[k] = deep_update(target, v)
            else:
                d[k] = v
        return d

    phase_node = all_phases.get("phases", {}).get(phase_name, {})
    parent_name = phase_node.get("inherits", "default")
    
    if parent_name and parent_name != phase_name:
        if parent_name == "default":
            parent_cfg = all_phases.get("default", {})
        else:
            parent_cfg = resolve_phase_launcher(all_phases, parent_name)
    else:
        parent_cfg = all_phases.get("default", {})

    return deep_update(copy.deepcopy(parent_cfg), phase_node)

def resolve_checkpoint_phase(ckpt_dir):
    """Name of the phase a checkpoint finished training under, or None.

    Reads the run's own params/env.yaml snapshot: the last entry of curriculum_phases is the
    phase the policy ended on, falling back to the base phase for a single-phase run.
    """
    params_yaml = os.path.join(os.path.dirname(os.path.abspath(ckpt_dir)), "params", "env.yaml")
    if not os.path.exists(params_yaml):
        return None
    try:
        with open(params_yaml, "r") as f:
            data = yaml.unsafe_load(f)
        curriculum = data.get("curriculum_phases") or []
        if curriculum:
            return curriculum[-1].get("name")
        return (data.get("p") or {}).get("name")
    except Exception:
        return None


def compute_all_curriculum_segments(yaml_data, available_phases, start_phase):
    if not yaml_data or "phases" not in yaml_data or start_phase not in available_phases:
        return [start_phase]
    
    start_idx = available_phases.index(start_phase)
    phases_to_check = available_phases[start_idx:]
    
    segments = []
    curr_seg_start = phases_to_check[0]
    curr_seg_end = phases_to_check[0]
    
    start_cfg = resolve_phase_launcher(yaml_data, curr_seg_start)
    start_env = start_cfg.get("env", {})
    curr_robot = start_env.get("robot_cfg", "")
    curr_terrain = start_env.get("terrain", "rough")
    
    for k in phases_to_check[1:]:
        cfg = resolve_phase_launcher(yaml_data, k)
        env = cfg.get("env", {})
        robot = env.get("robot_cfg", "")
        terrain = env.get("terrain", "rough")
        
        if robot == curr_robot and terrain == curr_terrain:
            curr_seg_end = k
        else:
            if curr_seg_start != curr_seg_end:
                segments.append(f"{curr_seg_start}_to_{curr_seg_end}")
            else:
                segments.append(curr_seg_start)
            curr_seg_start = k
            curr_seg_end = k
            curr_robot = robot
            curr_terrain = terrain
            
    if curr_seg_start != curr_seg_end:
        segments.append(f"{curr_seg_start}_to_{curr_seg_end}")
    else:
        segments.append(curr_seg_start)
        
    return segments

def rename_latest_run_dir(log_root, start_timestamp, target_name, existing_dirs=None):
    if not os.path.exists(log_root):
        return None
    
    candidates = []
    for d in os.listdir(log_root):
        if existing_dirs is not None and d in existing_dirs:
            continue
        full_path = os.path.join(log_root, d)
        if os.path.isdir(full_path):
            try:
                mtime = os.path.getmtime(full_path)
                ctime = os.path.getctime(full_path)
                if existing_dirs is not None or max(mtime, ctime) >= start_timestamp:
                    candidates.append((max(mtime, ctime), d, full_path))
            except Exception:
                pass
                
    if not candidates:
        return None
        
    candidates.sort(key=lambda x: x[0], reverse=True)
    latest_dir_name, latest_full_path = candidates[0][1], candidates[0][2]
    
    if not target_name or latest_dir_name == target_name:
        return os.path.abspath(latest_full_path)
        
    dest_path = os.path.join(log_root, target_name)
    if dest_path == latest_full_path:
        return os.path.abspath(dest_path)
        
    if os.path.exists(dest_path):
        idx = 2
        while os.path.exists(f"{dest_path}_{idx}"):
            idx += 1
        dest_path = f"{dest_path}_{idx}"
        
    try:
        os.rename(latest_full_path, dest_path)
        print(f"[Launcher] Renamed run directory from '{latest_dir_name}' to '{os.path.basename(dest_path)}'")
        return os.path.abspath(dest_path)
    except Exception as e:
        print(f"[WARNING] Could not rename '{latest_dir_name}' to '{os.path.basename(dest_path)}': {e}")
        return os.path.abspath(latest_full_path)

def find_highest_step_checkpoint(run_dir):
    if not run_dir or not os.path.exists(run_dir):
        return None
        
    search_pattern = os.path.join(run_dir, "**", "*.pt")
    all_pts = glob.glob(search_pattern, recursive=True)
    
    if not all_pts:
        return None
        
    numbered_ckpts = []
    for pt in all_pts:
        base = os.path.basename(pt)
        if base.startswith("agent_") and base.endswith(".pt") and base != "best_agent.pt":
            num_str = ''.join(filter(str.isdigit, base))
            if num_str:
                try:
                    numbered_ckpts.append((int(num_str), pt))
                except ValueError:
                    pass
                    
    if numbered_ckpts:
        numbered_ckpts.sort(key=lambda x: x[0], reverse=True)
        max_step, best_path = numbered_ckpts[0]
        print(f"[Launcher] Found latest curriculum checkpoint: {os.path.basename(best_path)} (step {max_step})")
        return os.path.abspath(best_path)
        
    best_agents = [p for p in all_pts if os.path.basename(p) == "best_agent.pt"]
    if best_agents:
        print(f"[Launcher] No numbered checkpoint found, falling back to: {os.path.basename(best_agents[0])}")
        return os.path.abspath(best_agents[0])
        
    return os.path.abspath(all_pts[0]) if all_pts else None

def ros2_launch(name, **launch_args):
    """Empty values are left out (ros2 launch rejects 'name:='), so the launch file's default applies."""
    def value(v):
        return str(v).lower() if isinstance(v, bool) else str(v)
    return ["ros2", "launch", "quadruped_bringup", name] + [f"{k}:={value(v)}" for k, v in launch_args.items()
                                                             if v is not None and v != ""]


def ros2_run(package, executable, *args):
    return ["ros2", "run", package, executable, *args]


def records_itself(cmd):
    return cmd[:2] == ["ros2", "launch"] and cmd[3] in RECORDING_LAUNCH_FILES


COMPILED = (".cpp", ".cc", ".c", ".hpp", ".h", ".msg", ".srv", ".action")


def _workspace_stale(stamp, signature):
    """True when the colcon install is missing, was built elsewhere (host vs Docker: other repo path
    or interpreter), or is older than a package manifest, a data folder or a C/C++ source.
    Symlink-install links each Python file, so editing one needs no rebuild; adding one does, and
    so does editing compiled code (an edited real_driver .cpp was never rebuilt)."""
    try:
        with open(stamp) as f:
            if f.read() != signature:
                return True
    except OSError:
        return True
    built = os.path.getmtime(stamp)
    for root, dirs, files in os.walk(os.path.join(REPO_DIR, "src")):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        if os.path.getmtime(root) > built:
            return True
        for f in files:
            if (f in ("package.xml", "setup.py", "setup.cfg", "CMakeLists.txt") or f.endswith(COMPILED)) \
                    and os.path.getmtime(os.path.join(root, f)) > built:
                return True
    return False


def _remove_dangling_links(*dirs):
    for d in dirs:
        for root, _, names in os.walk(d):
            for n in names:
                path = os.path.join(root, n)
                if os.path.islink(path) and not os.path.exists(path):
                    os.remove(path)


def workspace_env(env):
    """Build the ROS 2 packages under src/ if needed and return env with install/setup.bash sourced.
    colcon runs under the ROS 2 interpreter so the node scripts get its shebang (the Docker venv)."""
    stamp = os.path.join(REPO_DIR, "install", ".launcher_build_stamp")
    python = sys.executable if sys.version_info[:2] == (3, 10) else "/usr/bin/python3"
    signature = f"{REPO_DIR}\n{python}\n"
    if _workspace_stale(stamp, signature):
        print("[Launcher] Building ROS 2 packages (colcon build --symlink-install)...")
        _remove_dangling_links(os.path.join(REPO_DIR, "build"), os.path.join(REPO_DIR, "install"))
        subprocess.run([python, "-m", "colcon", "build", "--symlink-install", "--base-paths", "src"],
                       cwd=REPO_DIR, env=env, check=True)
        with open(stamp, "w") as f:
            f.write(signature)
    setup = os.path.join(REPO_DIR, "install", "setup.bash")
    out = subprocess.run(["bash", "-c", f'source "{setup}" && env -0'], env=env,
                         capture_output=True, check=True).stdout
    return dict(line.split("=", 1) for line in out.decode().split("\0") if "=" in line)


def run_foreground(cmd, env):
    """Ctrl+C reaches the child too (same process group), so wait for it to shut down on its own
    instead of killing it; a third Ctrl+C kills it."""
    proc = subprocess.Popen(cmd, env=env)
    interrupts = 0
    while True:
        try:
            return proc.wait()
        except KeyboardInterrupt:
            interrupts += 1
            if interrupts >= 3:
                proc.kill()


def alive(pid, name=""):
    """pid runs (and its command line has name: a reused pid is not it)."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return name.encode() in f.read()
    except OSError:
        return False


def start_mcp_server(url, env, *args):
    """[A]'s own mcp_server, when the URL is on this machine and nothing answers there; None when one already
    runs (another [A], or one started by hand) or the URL is another machine's. So a change for the LLM restarts
    [A] only, not the deploy. In its own session: the terminal's Ctrl+C reaches llm_host alone, whose last stop
    call (it cancels a Nav2 goal) still finds the server; stop_mcp_server ends it after.

    Its own session also keeps it alive when [A]'s launcher ends without its finally (the terminal closed): the
    next [A] then used that old server, with the old code and model (2026-11-04). The pid file names the server's
    group and its launcher: a server whose launcher is gone is stopped and started again."""
    from urllib.parse import urlparse
    u = urlparse(url)
    if u.hostname not in ("127.0.0.1", "localhost"):
        return None
    port = u.port or 80

    def up():
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
            return True
        except OSError:
            return False

    pid_file = os.path.join(tempfile.gettempdir(), f"quadruped_mcp_server_{port}.json")
    try:
        with open(pid_file) as f:
            old = json.load(f)
    except (OSError, ValueError):
        old = None
    if up() and old and alive(old["pgid"], "mcp_server") and not alive(old["launcher"], "launcher.py"):
        print(f"[Launcher] Stopping the mcp_server an earlier [A] left on port {port} (its launcher is gone)...")
        os.killpg(old["pgid"], signal.SIGINT)
        end = time.monotonic() + 10
        while up() and time.monotonic() < end:
            time.sleep(0.5)
        if up():
            os.killpg(old["pgid"], signal.SIGKILL)
            time.sleep(1.0)
    if up():
        print(f"[Launcher] Using the MCP server already on port {port}: its find_something keeps the model it started with.")
        return None
    print(f"[Launcher] Starting mcp_server on port {port} (it stops with [A])...")
    proc = subprocess.Popen(ros2_run("quadruped_operator", "mcp_server", f"--port={port}", *args), env=workspace_env(env),
                            cwd=REPO_DIR, start_new_session=True)
    with open(pid_file, "w") as f:
        json.dump({"pgid": proc.pid, "launcher": os.getpid()}, f)
    end = time.monotonic() + 60
    while not up():
        if proc.poll() is not None or time.monotonic() > end:
            stop_mcp_server(proc)
            sys.exit("[Launcher] mcp_server did not start: see its output above.")
        time.sleep(0.5)
    return proc


def ask_ollama_model(default, url="http://localhost:11434"):
    """The model for [A], by number from the ones this machine's Ollama has, or by name."""
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=3) as r:
            models = json.load(r).get("models", [])
    except (OSError, ValueError):
        print(f"[Launcher] Ollama does not answer at {url} (on the robot: sudo systemctl enable --now ollama).")
        models = None
    if models == []:
        # This morning's 404: an `ollama serve` started by hand reads another model folder than the service.
        print(f"[Launcher] Ollama at {url} has no models: is it a hand-started `ollama serve`, not the service?")
    for i, m in enumerate(models or [], 1):
        caps = m.get("capabilities") or []
        notes = [n for n, on in (("no tools", caps and "tools" not in caps), ("no vision", caps and "vision" not in caps),
                                 ("thinks: slow", "thinking" in caps)) if on]
        print(f"  [{i}] {m['name']:32s} {m.get('size', 0) / 1e9:4.1f} GB" + (f"  ({', '.join(notes)})" if notes else ""))
    answer = input(f"Ollama model, number or name [{default}]: ").strip()
    if answer.isdigit() and models and 1 <= int(answer) <= len(models):
        return models[int(answer) - 1]["name"]
    return answer or default


AGENT_TASKS = os.path.join(REPO_DIR, "Tools", "agent_tasks.yaml")
TRIALS_DIR = os.path.join(REPO_DIR, "logs", "thor")  # Tools/thor_trial.py's --root default


def ask_agent_task():
    """A task from Tools/agent_tasks.yaml by number, or a new prompt: {"id", "prompt", "success", "level"}."""
    try:
        with open(AGENT_TASKS) as f:
            tasks = (yaml.safe_load(f) or {}).get("tasks", [])
    except (OSError, yaml.YAMLError) as e:
        print(f"[Launcher] {AGENT_TASKS} not read ({e}): a new prompt only.")
        tasks = []
    print()
    for i, t in enumerate(tasks, 1):
        setup = f"  ({t['setup']})" if t.get("setup") else ""
        print(f"  [{i:2d}] {t['id']:4s} {t.get('level', ''):12s} {t['prompt']}{setup}")
    print("  [N]  a new prompt (or type it here)")
    while True:
        answer = input(f"Task, number or N [{'1' if tasks else 'N'}]: ").strip() or ("1" if tasks else "N")
        if answer.isdigit():
            if 1 <= int(answer) <= len(tasks):
                t = tasks[int(answer) - 1]
                if t.get("setup"):
                    print(f"  Set-up: {t['setup']}")
                print(f"  Success: {t.get('success', '')}")
                return {"id": str(t["id"]), "prompt": t["prompt"], "success": t.get("success", ""),
                        "level": t.get("level", "")}
            continue
        prompt = answer if len(answer) > 1 else ""
        while not prompt:
            prompt = input("Prompt: ").strip()
        tid = re.sub(r"[^A-Za-z0-9-]+", "-", input("Short id for the trial name [new]: ").strip()).strip("-")[:12]
        success = input("Success criterion, for trial.json (Enter = none): ").strip()
        return {"id": tid or "new", "prompt": prompt, "success": success, "level": ""}


def next_trial_name(task_id, model):
    """<task id>_<model>_<n> with the first n not in logs/thor/ (thor_trial.py never uses a name again)."""
    short = re.sub(r"[^A-Za-z0-9-]+", "-", model.split("/")[-1]).strip("-")[:28] or "model"
    n = 1
    while os.path.exists(os.path.join(TRIALS_DIR, f"{task_id}_{short}_{n}")):
        n += 1
    return f"{task_id}_{short}_{n}"


def stop_mcp_server(proc):
    if proc is None or proc.poll() is not None:
        return
    print("[Launcher] Stopping mcp_server...")
    os.killpg(proc.pid, signal.SIGINT)  # its group: ros2 run and the node under it
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)


def is_rsl_rl_module(module_path):
    """Modules cut from unitree_rl_lab (Simple, WalkTheseWays) train with their own rsl_rl scripts."""
    return os.path.exists(os.path.join(module_path, "scripts", "rsl_rl", "train.py"))


def rsl_rl_package(module_path):
    """The python package under source/, e.g. source/walk_these_ways."""
    source = os.path.join(module_path, "source")
    pkgs = sorted(d for d in os.listdir(source) if os.path.isdir(os.path.join(source, d, d)))
    return pkgs[0]


def unitree_tasks(module_path):
    """Task ids an rsl_rl module registers, read from source so Isaac Lab is not imported."""
    pkg = rsl_rl_package(module_path)
    found = []
    for init in sorted(glob.glob(os.path.join(module_path, "source", pkg, pkg, "tasks", "**", "__init__.py"),
                                 recursive=True)):
        try:
            with open(init) as f:
                found += re.findall(r'id="([\w-]+)"', f.read())
        except OSError:
            pass
    return found


def unitree_experiment(task):
    """rsl_rl's log folder for a task (cli_args.update_rsl_rl_cfg)."""
    return task.lower().replace("-", "_")


def prompt_auto_eval():
    """Offer to evaluate checkpoints in MuJoCo while training runs, but only where that can
    actually happen: eval_mujoco.py needs rclpy, which the Isaac venv does not have, so
    Tools/auto_eval.py has to find a ROS 2 interpreter to spawn it with. Asking first and
    failing later would waste the whole training run."""
    try:
        from Tools.auto_eval import resolve_eval_python
        prefix = resolve_eval_python()
    except Exception:
        prefix = None
    if not prefix:
        print("  (Background MuJoCo evaluation unavailable here: nothing on this machine can "
              "import rclpy.)")
        return 0
    if input("Evaluate checkpoints in MuJoCo while training? [y/N]: ").lower().strip() != "y":
        return 0
    raw = input("  Evaluate every how many steps? (default 50000): ").strip()
    try:
        return max(1, int(raw)) if raw else 50000
    except ValueError:
        return 50000


def start_auto_eval_watcher(log_root, start_ts, robot_key, every, env):
    """Background watcher that evaluates each new checkpoint on the interval. It prints to this
    terminal (a line per evaluation); the sweep's own output goes to <run>/checkpoints/auto_eval.log."""
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Tools", "auto_eval.py")
    os.makedirs(log_root, exist_ok=True)
    cmd = [sys.executable, "-u", script,
           "--log-root", os.path.abspath(log_root),
           "--after", f"{start_ts:.0f}",
           "--interval", str(every),
           "--robot", robot_key,
           "--parent-pid", str(os.getpid())]
    try:
        proc = subprocess.Popen(cmd, env=env, cwd=os.path.dirname(os.path.abspath(__file__)))
        print(f"[Launcher] Background evaluation every {every} steps (PID {proc.pid}).")
        return proc
    except Exception as e:
        print(f"[WARNING] Could not start the background evaluator: {e}")
        return None


def start_video_watcher(module_path, log_root, start_ts, env):
    """Modules with scripts/rsl_rl/video_watcher.py (Recovery) record each checkpoint with play.py
    beside training instead of train.py --video, which runs ~20x slower on this machine."""
    script = os.path.join(module_path, "scripts", "rsl_rl", "video_watcher.py")
    if not os.path.exists(script):
        return None
    os.makedirs(log_root, exist_ok=True)
    cmd = [sys.executable, "-u", script, "--log-root", os.path.abspath(log_root),
           "--after", f"{start_ts:.0f}", "--parent-pid", str(os.getpid())]
    try:
        proc = subprocess.Popen(cmd, env=env, cwd=module_path)
        print(f"[Launcher] Clips of every 500th checkpoint go to <run>/videos/progress (PID {proc.pid}).")
        return proc
    except Exception as e:
        print(f"[WARNING] Could not start the video watcher: {e}")
        return None


def stop_auto_eval_watcher(proc):
    """Stop it before the run folder is renamed -- an evaluation in flight writes its report next
    to the checkpoint it was given, and that path would no longer exist."""
    if not proc or proc.poll() is not None:
        return
    print("[Launcher] Stopping background evaluation...")
    proc.terminate()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()


def run_cli_menu():
    is_isaac = "env_isaacsim" in os.environ.get("VIRTUAL_ENV", "") or "env_isaacsim" in sys.executable
    is_robot = IS_ROBOT

    print("\n" + "=" * 50)
    print(" Quadruped Unified Launcher")
    print("=" * 50)
    
    if is_robot:
        print(" [HARDWARE]    Physical Robot (ARM64)")
    else:
        print(" [HARDWARE]    Remote PC/VDI (AMD64)")

    if IS_DOCKER:
        print(" [ENVIRONMENT] Docker Container Detected")
        print("               (IsaacLab options disabled)")
    elif is_isaac:
        print(" [ENVIRONMENT] IsaacSim Native Environment Detected")
    else:
        print(" [ENVIRONMENT] Host Native Environment")
        
    print("=" * 50 + "\n")

    # 1. Action Selection
    last_cmd = load_last_command()
    print("Select Action:")
    if last_cmd:
        print(f"  [0] Repeat Last: {last_cmd.get('action')} on {last_cmd.get('module_name')}")
        print("  " + "-" * 45)
    
    if not IS_DOCKER:
        print("  [1] Train Policy")
        print("  [2] Play IsaacLab")
        print("  " + "-" * 45)
        print("  [3] Play IsaacSim")
    else:
        print("  [X] Train Policy (AVAILABLE ONLY ON ISAACSIM VENV)")
        print("  [X] Play IsaacLab (AVAILABLE ONLY ON ISAACSIM VENV)")
        print("  " + "-" * 45)
        print("  [X] Play IsaacSim (AVAILABLE ONLY ON ISAACSIM VENV)")
        

    # Detect if we are in an environment that CANNOT run ROS 2 Humble natively
    requires_docker = not IS_DOCKER and sys.version_info[:2] != (3, 10)
    
    if not requires_docker:
        print("  [4] Play MuJoCo")
        print("  [5] Play Gazebo")
        print("  [6] Deploy to Robot")
        print("  [7] Evaluate Policy (MuJoCo)")
        print("  " + "-" * 45)
        print("  [C] Console")
        print("  [T] Hardware Tools (telemetry, joint tester, joint calibration)")
        print("  " + "-" * 45)
        print("  --- ROS 2 Tools ---")
        print("  [N] Navigation (SLAM + Nav2 + rviz)")
        print("  [L] 3D Mapping (Point-LIO + the app's voxel map)")
        print("  [I] Cameras (camera_bridge + the app's preview)")
        print("  [K] Remote Teleop / Eval Sweep")
        print("  [V] Visualizers")
        print("  [P] PlotJuggler")
        print("  [M] MCAP Log & Replay")
        print("  [R] RQT Graph")
        print("  [F] TF2 Tree")
        print("  [D] Discovery Server (needed for ROS 2 over WiFi)")
    else:
        print("  [X] Play MuJoCo (REQUIRES DOCKER OR PY3.10)")
        print("  [X] Play Gazebo (REQUIRES DOCKER OR PY3.10)")
        print("  [X] Deploy to Robot (REQUIRES DOCKER OR PY3.10)")
        print("  [X] Evaluate Policy (REQUIRES DOCKER OR PY3.10)")
        print("  " + "-" * 45)
        print("  [X] Console (REQUIRES DOCKER OR PY3.10)")
        print("  [X] Hardware Tools (REQUIRES DOCKER OR PY3.10)")
        print("  " + "-" * 45)
        print("  --- ROS 2 Tools ---")
        print("  [X] Navigation (REQUIRES DOCKER OR PY3.10)")
        print("  [X] 3D Mapping (REQUIRES DOCKER OR PY3.10)")
        print("  [X] Cameras (REQUIRES DOCKER OR PY3.10)")
        print("  [X] Remote Teleop (REQUIRES DOCKER OR PY3.10)")
        print("  [X] Visualizers (REQUIRES DOCKER OR PY3.10)")
        print("  [X] PlotJuggler (REQUIRES DOCKER OR PY3.10)")
        print("  [X] MCAP Log & Replay (REQUIRES DOCKER OR PY3.10)")
        print("  [X] RQT Graph (REQUIRES DOCKER OR PY3.10)")
        print("  [X] TF2 Tree (REQUIRES DOCKER OR PY3.10)")
        print("  [X] Discovery Server (REQUIRES DOCKER OR PY3.10)")
    print("  [A] LLM Agent (Ollama model drives the robot through mcp_server: the app's Chat tab, or a recorded trial)")

    action_map = {
        "0": "repeat",
        "1": "train",
        "2": "isaac_lab",
        "3": "isaac_sim",
        "4": "mujoco",
        "5": "gazebo",
        "6": "real_deploy",
        "7": "eval_policy",
        "n": "nav",
        "N": "nav",
        "l": "lio",
        "L": "lio",
        "i": "cameras",
        "I": "cameras",
        "k": "teleop",
        "K": "teleop",
        "v": "visualizers",
        "V": "visualizers",
        "c": "console",
        "C": "console",
        "t": "hardware_tools",
        "T": "hardware_tools",
        "p": "plotjuggler",
        "P": "plotjuggler",
        "m": "mcap",
        "M": "mcap",
        "r": "rqt_graph",
        "R": "rqt_graph",
        "f": "tf2_tree",
        "F": "tf2_tree",
        "d": "discovery_server",
        "D": "discovery_server",
        "a": "llm_agent",
        "A": "llm_agent",
    }
    
    default_action = "0" if last_cmd else "4"
    if requires_docker and default_action == "4":
        default_action = "None" # No valid default if MuJoCo is blocked

    choice = input(f"Enter choice [0-7, N, L, K, V, C, T, P, M, R, F, D, A] (default {default_action}): ").strip() or default_action
    action = action_map.get(choice.lower(), "None")
    
    if action == "hardware_tools":
        print("\n--- Hardware Tools ---")
        print("  [1] Telemetry Only (Real Driver, No Policy)")
        print("  [2] Joint Tester (Sine Wave Oscillation)")
        print("  [3] Joint Calibration (move each joint to its stops by hand)")
        hw_choice = input("Enter choice [1-3] (default 1): ").strip() or "1"
        if hw_choice == "2":
            action = "test_joints"
        elif hw_choice == "3":
            action = "calibrate_joints"
        else:
            action = "real_telemetry"
            
    if action == "teleop":
        tel_choice = input("Select Teleop [1: Keyboard, 2: Gamepad (Joy), 3: Eval Sweep (Gamepad), "
                           "4: Eval Sweep Report (from MCAP)] (default 1): ").strip() or "1"
        if tel_choice == "4":
            action = "sweep_report"
        elif tel_choice == "3":
            action = "teleop_sweep"
        elif tel_choice == "2":
            action = "teleop_joy"
        else:
            action = "teleop_keyboard"
            
    if action == "visualizers":
        vis_choice = input("Select Visualizer [1: MuJoCo Twin, 2: Gazebo Twin, 3: RViz (Nav2 view), 4: Foxglove] (default 1): ").strip() or "1"
        if vis_choice == "4":
            action = "foxglove"
        elif vis_choice == "3":
            action = "rviz"
        elif vis_choice == "2":
            action = "gazebo_twin"
        else:
            action = "mujoco_twin"
    
    # 1.1 Handle Repeat
    if action == "repeat" and last_cmd:
        # Load with defaults to avoid KeyError on old config files
        action = last_cmd.get("action", "mujoco")
        
        # Enforce Docker restrictions even on repeated commands
        if IS_DOCKER and action in ["train", "isaac_lab", "isaac_sim"]:
            print(f"\n[WARNING] Last action '{action}' is not available in Docker. Switching to MuJoCo.")
            action = "mujoco"
        
        if not IS_DOCKER and action in ["mujoco", "gazebo", "real_deploy", "real_telemetry", "mujoco_twin", "gazebo_twin", "rviz", "foxglove", "console", "test_joints", "calibrate_joints", "mcap_record", "mcap_replay_rosbag", "mcap_replay_interactive", "teleop_keyboard", "teleop_joy", "teleop_sweep", "rqt_graph", "tf2_tree", "nav", "lio", "cameras", "discovery_server", "agent_trial"]:
            if sys.version_info[:2] != (3, 10):
                print(f"\n[ERROR] Last action '{action}' requires Python 3.10 or Docker. Aborting.")
                sys.exit(1)

        return (
            last_cmd.get("module_name", "None"),
            last_cmd.get("module_path", "."),
            action,
            last_cmd.get("robot_cfg", "UNITREE_GO2_CFG"),
            last_cmd.get("terrain_cfg", "flat"),
            last_cmd.get("num_envs", "1"),
            last_cmd.get("ckpt"),
            last_cmd.get("teleop", False),
            last_cmd.get("headless", IS_DOCKER),
            last_cmd.get("video", False),
            last_cmd.get("run_name", ""),
            last_cmd.get("domain_id", "1"),
            last_cmd.get("use_estimator", False),
            last_cmd.get("no_ground_truth", False),
            last_cmd.get("show_ghost", True),
            last_cmd.get("record_session", False) and action not in ("real_deploy", "real_telemetry"),
            last_cmd.get("training_phase", ""),
            last_cmd.get("auto_eval", 0),
            last_cmd.get("sweep_opts", {}),
        )

    # 1.2 Validation
    if IS_DOCKER and choice in ["1", "2", "3"]:
        print("\n[ERROR] Training/IsaacSim actions are not available in Docker. Aborting.")
        sys.exit(1)
        
    if requires_docker and choice.lower() in ["4", "5", "6", "7", "k", "v", "c", "t", "p", "m", "r", "f"]:
        print(f"\n[ERROR] Action '{action}' requires ROS 2 Humble (Python 3.10).")
        print("        Please run this task inside DOCKER or switch to a 3.10 environment.")
        sys.exit(1)

    print(f"\n--- Selected Action: {action.upper()} ---\n")
    
    # Rename Terminator window pane based on action and environment
    try:
        if IS_ROBOT:
            env_str = "ROBOT"
        elif IS_DOCKER:
            env_str = "DOCKER"
        elif is_isaac:
            env_str = "ISAAC"
        else:
            env_str = "HOST"
            
        sys.stdout.write(f"\x1b]2;[{env_str}] {action.upper()}\x07")
        sys.stdout.flush()
    except Exception:
        pass

    # 2. Module Selection
    selected_module_name = "None"
    selected_module_path = "."
    
    # teleop_sweep is not in this list on purpose: it asks for the checkpoint the robot is running,
    # only to file the report under it later. sweep_report reads that back from the recording.
    if action not in ["mujoco_twin", "gazebo_twin", "rviz", "foxglove", "console", "teleop", "teleop_keyboard", "teleop_joy", "sweep_report", "test_joints", "calibrate_joints", "real_telemetry", "plotjuggler", "mcap", "rqt_graph", "tf2_tree", "nav", "lio", "cameras", "discovery_server", "llm_agent"]:
        modules = sorted([d for d in os.listdir(TASKS_DIR) if os.path.isdir(os.path.join(TASKS_DIR, d))])
        # Simple and WalkTheseWays (cut from unitree_rl_lab) live here so their logs sit alongside
        # the others (the eval viewer and the checkpoint list both read them in place), but they
        # carry their own rsl_rl scripts and no Quadruped task package. Train goes through its own
        # scripts/rsl_rl/train.py; the rest load the checkpoint through
        # quadruped_control/export.py, which reads rsl_rl archives directly.
        # Deploy is one of them: its run's params/deploy.yaml (kp 25, kd 0.5, 50 Hz, action
        # scale 0.25, default pose) matches what real_driver and robot_defaults.py apply.
        if action not in ("train", "eval_policy", "mujoco", "gazebo", "mujoco_twin", "real_deploy", "teleop_sweep"):
            modules = [m for m in modules if not is_rsl_rl_module(os.path.join(TASKS_DIR, m))]
        
        if not modules:
            print(f"[ERROR] No modules found in {TASKS_DIR}!")
            sys.exit(1)

        print("Select Module:")
        for i, m in enumerate(modules):
            print(f"  [{i+1}] {m}")
        
        module_choice = input(f"Enter choice [1-{len(modules)}] (default 1): ").strip() or "1"
        try:
            selected_module_name = modules[int(module_choice) - 1]
        except (ValueError, IndexError):
            selected_module_name = modules[0]

        selected_module_path = os.path.join(TASKS_DIR, selected_module_name)
        print(f"\n--- Operating on {selected_module_name} ---\n")

    # 3. Checkpoint Selection (Agent)
    # Search for any .pt files in logs folder recursively
    search_pattern = os.path.join(selected_module_path, "logs", "**", "*.pt")
    checkpoint_paths = glob.glob(search_pattern, recursive=True)
    
    # Also check a 'checkpoints' folder at the module root just in case
    checkpoint_paths += glob.glob(os.path.join(selected_module_path, "checkpoints", "*.pt"))
    
    # skrl writes one best_agent.pt per run, which is what this list is built from. rsl_rl
    # (IsaacLab_Tasks/Simple, WalkTheseWays) writes model_<iter>.pt instead and has no "best", so those
    # runs used to be invisible here and had to be hand-copied into Walk/logs under the right
    # name. Take the highest-ITERATION checkpoint of each rsl_rl run instead.
    #
    # By iteration, not by name: sorted alphabetically "model_900" beats "model_5999", which is
    # the same trap rsl_rl's own get_checkpoint_path falls into and silently hands back a
    # 15%-trained policy.
    all_ckpts = [p for p in checkpoint_paths if os.path.basename(p) == "best_agent.pt"]

    rsl_runs = {}
    for path in checkpoint_paths:
        m = re.fullmatch(r"model_(\d+)\.pt", os.path.basename(path))
        if not m:
            continue
        run_dir = os.path.dirname(path)
        step = int(m.group(1))
        if step >= rsl_runs.get(run_dir, (-1, None))[0]:
            rsl_runs[run_dir] = (step, path)
    # rsl_rl's save_interval is 100, so a run whose highest checkpoint is below that never
    # reached its first scheduled save -- it is an abort or a smoke test (the 49-iteration
    # height-scanner A/B, the runs killed at startup), and offering it for evaluation is noise.
    all_ckpts += [path for step, path in rsl_runs.values() if step >= 100]

    all_ckpts.sort(reverse=True)
    selected_ckpt = None

    if action not in ["teleop", "teleop_keyboard", "teleop_joy", "sweep_report", "mujoco_twin", "gazebo_twin", "rviz", "foxglove", "console", "test_joints", "calibrate_joints", "real_telemetry", "plotjuggler", "mcap", "rqt_graph", "tf2_tree", "nav", "lio", "cameras", "discovery_server", "llm_agent"]:
        print("\nSelect Trained Checkpoint (Agent):")
        if action == "train":
            print("  [0] Train from Scratch (None)")
        
        if not all_ckpts:
            print(f"  [X] No checkpoints found automatically in:")
            print(f"      - {os.path.join(selected_module_path, 'logs/')}")
            print(f"      - {os.path.join(selected_module_path, 'checkpoints/')}")
        
        for i, path in enumerate(all_ckpts):
            print(f"  [{i+1}] {ckpt_display_name(path)} ({os.path.basename(path)})")
        
        print("  [M] Enter Manual Path")
        
        default_val = "0" if action == "train" else ("1" if all_ckpts else "M")
        ckpt_choice = input(f"Enter choice [0-{len(all_ckpts)} or M] (default {default_val}): ").strip() or default_val
        
        if ckpt_choice.lower() == "m":
            selected_ckpt = input("Enter full path to .pt file: ").strip()
        elif ckpt_choice == "0" and action == "train":
            selected_ckpt = None
        else:
            try:
                selected_ckpt = all_ckpts[int(ckpt_choice) - 1]
            except (ValueError, IndexError):
                selected_ckpt = all_ckpts[0] if all_ckpts else None

    if selected_ckpt:
        ckpt_dir = os.path.dirname(selected_ckpt)
        other_ckpts = glob.glob(os.path.join(ckpt_dir, "*.pt"))
        if len(other_ckpts) > 1:
            print(f"\nSelect Specific Checkpoint from this Run:")
            
            def extract_step(filepath):
                base = os.path.basename(filepath)
                if base == "best_agent.pt": return float('inf')
                try:
                    return int(''.join(filter(str.isdigit, base)))
                except ValueError:
                    return -1
                    
            other_ckpts.sort(key=extract_step, reverse=True)
            
            for i, p in enumerate(other_ckpts):
                print(f"  [{i+1}] {os.path.basename(p)}")
                
            sub_choice = input(f"Enter choice [1-{len(other_ckpts)}] (default 1): ").strip() or "1"
            try:
                selected_ckpt = other_ckpts[int(sub_choice) - 1]
            except (ValueError, IndexError):
                selected_ckpt = other_ckpts[0]
                
        print(f"[Launcher] Selected agent: {selected_ckpt}")

    # 4. Environment & Options
    # Load default domain from config.yaml
    default_domain = "1"
    try:
        with open(CONFIG_PATH, 'r') as f:
            cfg_data = yaml.safe_load(f)
            default_domain = str(cfg_data.get("network", {}).get("ros_domain_id", "1"))
    except Exception:
        pass

    domain_id = default_domain
    if action not in ["train", "isaac_lab", "eval_policy", "discovery_server", "sweep_report", "llm_agent"]:
        domain_id = input(f"Enter ROS_DOMAIN_ID (default {default_domain}): ").strip() or default_domain
    robot_cfg = "UNITREE_GO2_CFG" # Default for now
    terrain_cfg = "flat"
    num_envs = 1
    headless = IS_ROBOT
    video = False
    teleop = False
    if action in ["mujoco", "gazebo", "real_deploy", "isaac_sim"]:
        teleop = True # Always active internally via /cmd_vel subscription
    run_name = ""
    use_estimator = False
    no_ground_truth = False
    show_ghost = True
    training_phase = ""
    auto_eval = 0
    sweep_opts = {}  # teleop_sweep: walk_s / ramp_s / axes; sweep_report: recordings

    if action in ["train", "isaac_lab", "eval_policy", "isaac_sim", "mujoco", "gazebo"]:
        if action in ["isaac_sim", "mujoco", "gazebo", "eval_policy"]:
            robot_choice = input("Select Robot [1: Go2, 2: Go1, 3: A1] (default 1): ").strip() or "1"
            robot_cfg = {"1": "UNITREE_GO2_CFG", "2": "UNITREE_GO1_CFG", "3": "UNITREE_A1_CFG"}.get(robot_choice, "UNITREE_GO2_CFG")
        elif action in ["isaac_lab"]:
            robot_choice = input("Select Robot [1: Go2, 2: Go1, 3: A1, 4: All (Mixed)] (default 1): ").strip() or "1"
            robot_cfg = {"1": "UNITREE_GO2_CFG", "2": "UNITREE_GO1_CFG", "3": "UNITREE_A1_CFG", "4": "RANDOM"}.get(robot_choice, "UNITREE_GO2_CFG")
        else:
            robot_cfg = "RANDOM" # Will be overridden by YAML or fallback to default
        
        # MuJoCo reads the same QUADRUPED_TERRAIN as training does; "rough"
        # puts it on a randomised heightfield instead of an infinite plane.
        # Amplitude and patch size live under `terrain:` in quadruped_bringup/config/config.yaml.
        if action == "mujoco":
            terrain_choice = input("Select Terrain [1: flat, 2: rough, 3: stairs, 4: narrow stairs, 5: spikes] (default 1): ").strip() or "1"
            terrain_cfg = {"2": "rough", "3": "stairs", "4": "narrow", "5": "spikes"}.get(terrain_choice, "flat")
            lidar_choice = input("Lidar input for lidar policies [1: L1 through lidar_fan, as on the robot, 2: exact fan rays] (default 1): ").strip() or "1"
            os.environ["QUADRUPED_LIDAR"] = "fan" if lidar_choice == "2" else "l1"
        elif action == "isaac_lab":
            terrain_choice = input("Select Terrain [1: flat, 2: rough] (default 1): ").strip() or "1"
            terrain_cfg = "rough" if terrain_choice == "2" else "flat"
        elif action == "gazebo":
            world_choice = input("Select World [1: flat, 2: nav (walls, obstacles, cones, lidar + camera)] (default 2): ").strip() or "2"
            terrain_cfg = "nav" if world_choice == "2" else "flat"
            if terrain_cfg == "nav":
                spawn_choice = input("Spawn [1: origin, 2: random free spot] (default 2): ").strip() or "2"
                if spawn_choice == "2":
                    terrain_cfg = "nav_random"
        else:
            terrain_cfg = ""
        
        if action == "train":
            num_envs = input("Number of Envs (Enter to use YAML, or type number): ").strip() or ""
        else:
            num_envs = input("Number of Envs (default 1): ").strip() or "1"
        
        if not IS_ROBOT:
            if action in ["eval_policy", "train"]:
                # Both run long and much faster without a viewer -- a batch evaluation
                # and a multi-thousand-env training run alike -- so default to headless.
                headless = input("Headless Mode? [Y/n] (default Y): ").lower().strip() != "n"
            else:
                headless = input("Headless Mode? [y/N]: ").lower().strip() == "y"

        if action == "train" and is_rsl_rl_module(selected_module_path):
            robot_cfg = "UNITREE_GO2_CFG"
            tasks = unitree_tasks(selected_module_path)
            default_task = tasks[0]
            if selected_ckpt:
                exp = os.path.basename(os.path.dirname(os.path.dirname(selected_ckpt)))
                default_task = next((t for t in tasks if unitree_experiment(t) == exp), default_task)
            default_idx = tasks.index(default_task) + 1 if default_task in tasks else 1
            print("Select Task:")
            for i, t in enumerate(tasks):
                print(f"  [{i+1}] {t}")
            choice = input(f"Enter choice [1-{len(tasks)}] (default {default_idx}): ").strip() or str(default_idx)
            try:
                task = tasks[int(choice) - 1]
            except (ValueError, IndexError):
                task = tasks[default_idx - 1]
            iters = input("Max iterations (default 3000): ").strip()
            sweep_opts = {"task": task, "max_iterations": iters if iters.isdigit() else "3000"}
            run_name = input("Enter Run Name (optional): ").strip()
            video = input("Record Video? [y/N]: ").lower().strip() == "y"
            auto_eval = prompt_auto_eval()

        if action == "train" and not is_rsl_rl_module(selected_module_path):
            # Dynamically extract phases from training_phases.yaml if available
            available_phases = ["phase1", "phase2", "phase3"] # fallback
            default_phase_idx = "3"
            
            # Search only in the source directory to avoid picking up backups in logs/
            source_dir = os.path.join(selected_module_path, "source")
            yaml_files = glob.glob(os.path.join(source_dir, "**", "training_phases.yaml"), recursive=True)
            yaml_data = {}
            if yaml_files:
                try:
                    with open(yaml_files[0], 'r') as f:
                        yaml_data = yaml.safe_load(f)
                        if "phases" in yaml_data:
                            extracted_phases = list(yaml_data["phases"].keys())
                            if extracted_phases:
                                available_phases = extracted_phases
                                default_phase_idx = str(len(available_phases))
                except Exception:
                    pass
                    
            phase_options_str = ", ".join([f"{i+1}: {p}" for i, p in enumerate(available_phases)])
            phase_choice = input(f"Select Training Phase [{phase_options_str}] (default {default_phase_idx}): ").strip() or default_phase_idx
            
            try:
                phase_idx = int(phase_choice) - 1
                training_phase = available_phases[phase_idx] if 0 <= phase_idx < len(available_phases) else f"phase{phase_choice}"
            except ValueError:
                training_phase = phase_choice
                
            # Curriculum sequence logic
            all_segments = compute_all_curriculum_segments(yaml_data, available_phases, training_phase)
            first_segment = all_segments[0] if all_segments else training_phase
            
            if first_segment != training_phase:
                ans = input(f"Run as Curriculum Sequence ({training_phase} up to {first_segment.split('_to_')[-1]})? [y/N]: ").lower().strip()
                if ans == "y":
                    training_phase = first_segment
                
            training_segments = [training_phase]
            if len(all_segments) > 1 and training_phase == first_segment:
                next_segments_str = ", ".join(all_segments[1:])
                ans_chain = input(f"Auto-launch remaining curriculum segments sequentially ({next_segments_str})? [Y/n]: ").lower().strip()
                if ans_chain != "n":
                    training_segments = all_segments
                    training_phase = training_segments
                
            run_name = input("Enter Run Name (optional): ").strip()
            video = input("Record Video? [y/N]: ").lower().strip() == "y"
            auto_eval = prompt_auto_eval()
            
        if action == "isaac_lab":
            ans = input("Enable Manual Keyboard Control? [y/N]: ").lower().strip()
            if ans == "y":
                teleop = True

    if action in ["mujoco", "gazebo", "isaac_sim", "eval_policy"]:
        ans = input("Use State Estimator? [Y/n] (default Y): ").lower().strip()
        use_estimator = ans != "n"

    if action == "mujoco":
        # The simulator can hand the pipeline a true base pose and velocity; the
        # real robot cannot measure either. Withholding them makes MuJoCo see
        # exactly what deploy sees, so a problem shows up here instead of on the
        # robot. Forces the estimator on, since sim velocity would be zero.
        ans = input("Simulator ground truth (pos/vel)? [Y/n] (default Y, n = match real robot): ").lower().strip()
        no_ground_truth = ans == "n"

    if action == "mujoco_twin":
        # Second transparent green robot drawn from /commands/joint_commands,
        # for comparing what was commanded against what the joints actually did.
        ans = input("Show commanded-position ghost (green robot)? [Y/n] (default Y): ").lower().strip()
        show_ghost = ans != "n"

    if action == "teleop_sweep":
        def ask_number(prompt, default):
            raw = input(prompt).strip()
            try:
                return str(float(raw)) if raw else default
            except ValueError:
                print(f"[Launcher] '{raw}' is not a number, using {default}.")
                return default
        sweep_opts = {
            "axes": (input("Axes to sweep (default x,y,yaw): ").strip() or "x,y,yaw").replace(" ", ""),
            # The table goes to 1.0 on every axis; the robot is only swept up to 0.5 m/s for now.
            "max_lin_speed": ask_number("Max linear speed, m/s (default 0.5): ", "0.5"),
            "max_yaw_rate": ask_number("Max yaw rate, rad/s (default 1.0): ", "1.0"),
            # x and y walk a set distance, so every speed fits the room - the MuJoCo sweep's 30 s is
            # 15 m at 0.5 m/s. 0.0 and yaw go nowhere and walk the max time instead.
            "walk_m": ask_number("Walking distance for x/y speeds, metres (default 4, 0 = fixed time): ", "4"),
        }
        if float(sweep_opts["walk_m"]) > 0:
            # Capped, or the slow end takes minutes: 4 m at 0.05 m/s is 80 s.
            sweep_opts["walk_s"] = ask_number("Max walk time per speed, also the time for 0 and yaw, seconds (default 30): ", "30")
        else:
            sweep_opts["walk_s"] = ask_number("Walk time per speed, seconds (default 10): ", "10")
        sweep_opts["ramp_s"] = ask_number("Ramp up to each speed, seconds (default 0 = step, like the MuJoCo sweep): ", "0")

    # Auto-record prompt if launching driver
    record_session = False
    if action in ["mujoco", "gazebo", "isaac_sim"]:
        # Recording is opt-in: default N regardless of logging.auto_record in config.yaml.
        record_session = input("Record this session to MCAP? [y/N]: ").lower().strip() == "y"
    elif action == "teleop_sweep":
        # Default yes here: the sweep measures nothing itself, the recording is the measurement.
        record_session = input("Record this sweep to MCAP? [Y/n] (default Y): ").lower().strip() != "n"
        if not record_session:
            print("[Launcher] Not recording - Tools/sweep_report.py will have nothing to read.")

    if action == "mcap":
        # MCAP Log & Replay sub-menu
        print("\n--- MCAP Telemetry Manager ---")
        print("  [WARNING] If you started MuJoCo, Gazebo or IsaacSim with auto-record enabled, it is already recording!")
        print("  [1] Record Topics (Ros2 Bag)")
        print("  [2] Replay (Ros2 Bag)")
        print("  [3] Replay (Custom Script)")
        mcap_choice = input("Enter choice [1-3] (default 3): ").strip() or "3"
        
        # Load record_dir from config
        record_dir = "Mcap/Recordings"
        try:
            with open(CONFIG_PATH, 'r') as f:
                cfg_data = yaml.safe_load(f)
                record_dir = cfg_data.get("logging", {}).get("record_dir", "Mcap/Recordings")
        except Exception:
            pass
            
        os.makedirs(record_dir, exist_ok=True)

        if mcap_choice == "1":
            action = "mcap_record"
            filename = input("Enter output directory name (optional, e.g. run1): ").strip()
            if not filename:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"run_{timestamp}"
            run_name = os.path.join(record_dir, filename)
            sweep_opts["lidar"] = input("Include the lidar point clouds (/lidar/points*, /lio/cloud*, /lio/map)? [y/N]: ").lower().strip() == "y"
            sweep_opts["camera"] = input("Include the camera videos (compressed; raw images are never recorded)? [y/N]: ").lower().strip() == "y"
        else:
            if mcap_choice == "2":
                action = "mcap_replay_rosbag"
            else:
                action = "mcap_replay_interactive"
                
            # List files and directories
            items = sorted(os.listdir(record_dir))
            files = []
            for item in items:
                full_path = os.path.join(record_dir, item)
                if item.endswith(".mcap") or os.path.isdir(full_path):
                    files.append(item)

            if not files:
                print(f"[Launcher] No recorded sessions found in '{record_dir}/'.")
                sys.exit(0)
            print("\nSelect Session to Play Back:")
            for i, f in enumerate(files):
                print(f"  [{i+1}] {f}")
            f_choice = input(f"Enter choice [1-{len(files)}] (default 1): ").strip() or "1"
            try:
                selected_file = files[int(f_choice) - 1]
            except (ValueError, IndexError):
                selected_file = files[0]
            run_name = os.path.join(record_dir, selected_file)

    if action == "sweep_report":
        record_dir = "Mcap/Recordings"
        try:
            with open(CONFIG_PATH, 'r') as f:
                record_dir = (yaml.safe_load(f) or {}).get("logging", {}).get("record_dir", record_dir)
        except Exception:
            pass
        sessions = sorted(
            (d for d in os.listdir(record_dir) if d.startswith("run_teleop_sweep_")), reverse=True
        ) if os.path.isdir(record_dir) else []
        if not sessions:
            print(f"[Launcher] No Eval Sweep recordings (run_teleop_sweep_*) in '{record_dir}/'.")
            sys.exit(0)
        print("\nSelect Eval Sweep Recording(s):")
        for i, s in enumerate(sessions):
            print(f"  [{i+1}] {s}")
        picks = input(f"Enter choice(s), e.g. 1 or 1,3 to merge [1-{len(sessions)}] (default 1): ").strip() or "1"
        chosen = []
        for p in picks.replace(" ", "").split(","):
            try:
                chosen.append(os.path.abspath(os.path.join(record_dir, sessions[int(p) - 1])))
            except (ValueError, IndexError):
                print(f"[Launcher] Ignoring '{p}'.")
        if not chosen:
            sys.exit(0)
        sweep_opts = {"recordings": chosen}

    if action == "nav":
        map_dir = os.path.join(REPO_DIR, "maps")
        maps = sorted(f[:-5] for f in os.listdir(map_dir)
                      if f.endswith(".yaml") and not f.endswith("_keepout.yaml")) if os.path.isdir(map_dir) else []
        print("\nSelect Map:")
        print("  [0] Build a new map (SLAM)")
        for i, m in enumerate(maps):
            keepout = " + keepout zones" if os.path.exists(os.path.join(map_dir, f"{m}_keepout.yaml")) else ""
            print(f"  [{i + 1}] {m}{keepout}")
        default_map = str(maps.index("nav") + 1) if "nav" in maps else "0"
        pick = input(f"Enter choice [0-{len(maps)}] (default {default_map}): ").strip() or default_map
        chosen_map = maps[int(pick) - 1] if pick.isdigit() and 0 < int(pick) <= len(maps) else ""
        initial_pose = "0,0,0"
        auto_localize = False
        if chosen_map:
            pose_choice = input("Robot start [1: map origin, 2: unknown, find it with the localize skill] (default 2): ").strip() or "2"
            initial_pose = "0,0,0" if pose_choice == "1" else "unknown"
        if initial_pose == "unknown":
            auto_localize = input("Localize automatically once in policy mode? [Y/n] (default Y): ").lower().strip() != "n"
        sweep_opts = {"map": chosen_map, "initial_pose": initial_pose, "auto_localize": auto_localize}

    if action == "cameras":
        try:
            with open(CONFIG_PATH, "r") as f:
                cams = list(((yaml.safe_load(f) or {}).get("cameras") or {}).keys())
        except Exception:
            cams = []
        print(f"\nCameras in config.yaml: {', '.join(cams) or 'none'}")
        only = input("Which ones, comma-separated [all]: ").strip()
        sim = False
        if not IS_ROBOT:
            sim = (input("Source [1: Gazebo nav world, 2: the real robot] (default 1): ").strip() or "1") == "1"
        check = input("Also draw the lidar on the image to check the mount (camera_lidar_check)? [y/N]: ").lower().strip() == "y"
        check_camera = ""
        if check:
            check_camera = input(f"Camera to check [{cams[0] if cams else 'front'}]: ").strip()
        detect = input("Also detect objects (object_detector, config.yaml's detector:)? [y/N]: ").lower().strip() == "y"
        classes = ""
        if detect:
            look = input("Look for [1: config.yaml's detector: classes, 2: traffic cones only] (default 2): ").strip() or "2"
            classes = "traffic cone" if look == "2" else ""
        map_objects = detect and input("Also put them on the map (object_mapper; needs [N] running)? [y/N]: ").lower().strip() == "y"
        sweep_opts = {"only": only, "sim": sim, "check": check, "check_camera": check_camera, "detect": detect,
                      "classes": classes, "map_objects": map_objects}

    if action == "llm_agent":
        print("\n--- LLM Agent ---")
        print("  [1] Chat (tasks from the app's Chat tab)")
        print("  [2] Recorded trial (one task: MCAP, agent log, map and camera videos; THOR_TESTS.md)")
        if (input("Enter choice [1-2] (default 1): ").strip() or "1") == "2":
            if requires_docker:
                print("\n[ERROR] A recorded trial requires ROS 2 Humble (Python 3.10): run it inside DOCKER.")
                sys.exit(1)
            action = "agent_trial"

    if action == "agent_trial":
        print("\nNeeds the robot running ([6]). Each trial starts its own Nav2 ([N]: stop yours first), so that it")
        print("starts with nothing mapped, and the cameras ([I]) when they do not run. Starts mcp_server for the")
        print("trial if none runs here. Ollama must serve the model on this machine.")
        model_def = "qwen3vl-2b-gpu" if IS_ROBOT else "qwen3.8:27b"
        url = input("MCP server [http://127.0.0.1:8765/mcp]: ").strip() or "http://127.0.0.1:8765/mcp"
        model = ask_ollama_model(model_def)
        # Fixed for all models and set-ups (THOR_TESTS.md): the 9B fits it on the Orin NX.
        ctx = input("Context tokens [65536]: ").strip() or "65536"
        # The agent thinks before each step (slower); the watcher during walks never does (mcp_server _watch).
        think = input("Let the agent think first (slower)? [y/N]: ").lower().strip() == "y"
        task = ask_agent_task()
        demo = task["level"] == "demo"
        minutes = input(f"Minutes, 0 = no limit [{0 if demo else 5}]: ").strip() or ("0" if demo else "5")
        max_calls = input(f"Max tool calls [{200 if demo else 60}]: ").strip() or ("200" if demo else "60")
        map_dir = os.path.join(REPO_DIR, "maps")
        maps = sorted(f[:-5] for f in os.listdir(map_dir)
                      if f.endswith(".yaml") and not f.endswith("_keepout.yaml")) if os.path.isdir(map_dir) else []
        print("\nMap for each trial:")
        print("  [0] A new map (SLAM from empty, as StreamVLN: nothing known at the start)")
        for i, m in enumerate(maps):
            print(f"  [{i + 1}] {m} (AMCL)")
        pick = input(f"Enter choice [0-{len(maps)}] (default 0): ").strip() or "0"
        chosen_map = maps[int(pick) - 1] if pick.isdigit() and 0 < int(pick) <= len(maps) else ""
        # The same start pose each trial (THOR_TESTS.md), so it is given, not found by the localize skill.
        initial_pose = (input("Robot start on the map, x,y,yaw [0,0,0]: ").strip() or "0,0,0") if chosen_map else ""
        lidar = input("Also record the lidar clouds (to run SLAM again offline)? [y/N]: ").lower().strip() == "y"
        sweep_opts = {"url": url, "model": model, "ctx": ctx, "task_id": task["id"], "prompt": task["prompt"],
                      "success": task["success"], "minutes": minutes, "max_calls": max_calls, "lidar": lidar,
                      "think": think, "map": chosen_map, "initial_pose": initial_pose}

    if action == "llm_agent":
        print("\nNeeds the robot running ([4], [5] or [6]), plus [N] for go_to and [I] for the camera. Starts")
        print("mcp_server for its run if none runs here. Ollama must serve the model on this machine.")
        # On the Jetson the model shares the 7 GB with the stack: a small one, and a context that fits beside it.
        model_def, ctx_def, keep_def = ("qwen3vl-2b-gpu", "8192", "12") if IS_ROBOT else ("qwen3.8:27b", "32768", "40")
        url = input("MCP server [http://127.0.0.1:8765/mcp]: ").strip() or "http://127.0.0.1:8765/mcp"
        model = ask_ollama_model(model_def)
        ctx = input(f"Context tokens [{ctx_def}]: ").strip() or ctx_def
        # The tasks come from the app's Chat tab (llm_host --app); the model stays loaded between chats.
        minutes = input("Minutes for each chat, 0 = no limit [10]: ").strip() or "10"
        sweep_opts = {"url": url, "model": model, "ctx": ctx, "keep": keep_def, "minutes": minutes}

    if action == "lio":
        save = input("Save the 3D map to third_party/point_lio_ros2/PCD/scans.pcd on exit? [y/N]: ").lower().strip() == "y"
        voxel_cm = input("Voxel size for the app's 3D map, cm [5]: ").strip()
        try:
            voxel = float(voxel_cm) / 100 if voxel_cm else None
            if voxel is not None and voxel <= 0:
                raise ValueError
        except ValueError:
            print(f"'{voxel_cm}' is not a positive number: using 5 cm.")
            voxel = None
        sweep_opts = {"save": save, "voxel": voxel}

    return selected_module_name, selected_module_path, action, robot_cfg, terrain_cfg, num_envs, selected_ckpt, teleop, headless, video, run_name, domain_id, use_estimator, no_ground_truth, show_ghost, record_session, training_phase, auto_eval, sweep_opts

def main():
    (
        module_name,
        module_path,
        action,
        robot_cfg,
        terrain_cfg,
        num_envs,
        ckpt,
        teleop,
        headless,
        video,
        run_name,
        domain_id,
        use_estimator,
        no_ground_truth,
        show_ghost,
        record_session,
        training_phase,
        auto_eval,
        sweep_opts,
    ) = run_cli_menu()

    # Save for next time
    save_last_command({
        "module_name": module_name,
        "module_path": module_path,
        "action": action,
        "robot_cfg": robot_cfg,
        "terrain_cfg": terrain_cfg,
        "num_envs": num_envs,
        "ckpt": ckpt,
        "teleop": teleop,
        "headless": headless,
        "video": video,
        "run_name": run_name,
        "domain_id": domain_id,
        "use_estimator": use_estimator,
        "no_ground_truth": no_ground_truth,
        "show_ghost": show_ghost,
        "record_session": record_session,
        "training_phase": training_phase,
        "auto_eval": auto_eval,
        "sweep_opts": sweep_opts,
    })

    print("\n" + "=" * 50)
    print(f"Launching {action.upper()} Mode for {module_name}!")
    print(f"Robot:    {robot_cfg}")
    if action in ["isaac_lab", "mujoco"]:
        print(f"Terrain:  {terrain_cfg}")
    print(f"Domain ID: {domain_id}")
    if training_phase:
        display_phase = ", ".join(training_phase) if isinstance(training_phase, list) else str(training_phase)
        print(f"Phase:    {display_phase}")
    if ckpt:
        print(f"Checkpoint: {ckpt_display_name(ckpt)}")
    if auto_eval:
        print(f"Auto-eval: every {auto_eval} steps (MuJoCo, in the background)")
    print(f"Teleop:   {teleop}")
    print("=" * 50 + "\n")

    # Set up environment variables
    env = os.environ.copy()
    env["ROS_DOMAIN_ID"] = str(domain_id)

    # ROS 2 discovery: multicast on cable, discovery server over the robot's WiFi AP.
    discovery_server, discovery_local_ip = resolve_discovery_server()
    if discovery_server:
        env["ROS_DISCOVERY_SERVER"] = discovery_server
        # Without this the CLI only sees topics it matched itself, so `ros2 topic
        # list` looks broken even when discovery is working. Newer FastDDS (the
        # PC's 2.6.11) reads it; the robot's 2.6.6 does not (write_fastdds_profile).
        env["ROS_SUPER_CLIENT"] = "TRUE"
        print(f"[Launcher] Wireless path detected -> ROS_DISCOVERY_SERVER={discovery_server}")
        # The tools that list the whole graph (record -a, graph and topic pickers) need a super client.
        profile = write_fastdds_profile(discovery_local_ip, discovery_server if action in (
            "mcap_record", "agent_trial", "rqt_graph", "tf2_tree", "rviz", "foxglove", "plotjuggler") else None)
        if profile:
            env["FASTRTPS_DEFAULT_PROFILES_FILE"] = profile
            print(f"[Launcher] FastDDS pinned to {discovery_local_ip} ({profile})")
        print(f"[Launcher] Requires 'fast-discovery-server -i 0 -l {discovery_server.replace(':', ' -p ')}' on the robot.")
    else:
        # Be authoritative: a stale export from a previous wireless session would
        # otherwise break discovery once you are back on cable.
        env.pop("ROS_DISCOVERY_SERVER", None)
        env.pop("ROS_SUPER_CLIENT", None)
        # Only drop a profile we generated - never a hand-picked one.
        if "quadruped_fastdds_" in env.get("FASTRTPS_DEFAULT_PROFILES_FILE", ""):
            env.pop("FASTRTPS_DEFAULT_PROFILES_FILE", None)

    if (discovery_server or None) != (os.environ.get("ROS_DISCOVERY_SERVER") or None):
        # The daemon caches the previous discovery view across cable/WiFi switches.
        try:
            subprocess.run(["ros2", "daemon", "stop"], env=env, timeout=10,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
    env["QUADRUPED_ROBOT_CFG"] = robot_cfg
    env["QUADRUPED_ROBOT"] = robot_cfg
    if teleop:
        env["QUADRUPED_TELEOP"] = "1"
    if training_phase:
        env["QUADRUPED_TRAINING_PHASE"] = ", ".join(training_phase) if isinstance(training_phase, list) else str(training_phase)
    
    # Search for OBS_DIM in the same folder as the checkpoint
    if ckpt:
        ckpt_dir = os.path.dirname(ckpt)
        params_dir = os.path.abspath(os.path.join(ckpt_dir, "..", "params"))
        agent_cfg = os.path.join(params_dir, "agent.yaml")
        env_cfg_path = os.path.join(params_dir, "env.yaml")
        obs_dim = 0
        
        # Try agent.yaml first
        if os.path.exists(agent_cfg):
            try:
                with open(agent_cfg, 'r') as f:
                    data = yaml.load(f, Loader=yaml.UnsafeLoader)
                    obs_dim = data.get("models", {}).get("policy", {}).get("input_shape", [0])[0]
            except Exception:
                pass
                
        # Try env.yaml if not found in agent.yaml
        if not obs_dim and os.path.exists(env_cfg_path):
            try:
                with open(env_cfg_path, 'r') as f:
                    data = yaml.load(f, Loader=yaml.UnsafeLoader)
                    obs_dim = data.get("observation_space", 0)
            except Exception:
                pass
                
        if obs_dim:
            env["QUADRUPED_OBS_DIM"] = str(obs_dim)
            print(f"[INFO] Detected observation dimension from checkpoint: {obs_dim}")

    # Prepare environment
    if terrain_cfg:
        env["QUADRUPED_TERRAIN"] = terrain_cfg

    # Inject the task module's source directory into PYTHONPATH so that Quadruped.tasks can be imported
    source_path = os.path.abspath(os.path.join(module_path, "source", "Quadruped"))
    if os.path.exists(source_path):
        current_pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{source_path}:{current_pythonpath}" if current_pythonpath else source_path

    # Final Command Assembly
    abs_ckpt = os.path.abspath(ckpt) if ckpt else ""
    obs_dim = env.get("QUADRUPED_OBS_DIM", "51")

    def get_robot_key(cfg):
        return {
            "UNITREE_A1_CFG": "a1",
            "UNITREE_GO1_CFG": "go1",
            "UNITREE_GO2_CFG": "go2",
        }.get(cfg or "", "go2")

    robot_key = get_robot_key(robot_cfg)

    if action == "train" and is_rsl_rl_module(module_path):
        task = (sweep_opts or {}).get("task") or unitree_tasks(module_path)[0]
        log_root = os.path.join(module_path, "logs", "rsl_rl", unitree_experiment(task))
        cmd = [sys.executable, os.path.join("scripts", "rsl_rl", "train.py"), f"--task={task}"]
        if num_envs:
            cmd.append(f"--num_envs={num_envs}")
        cmd.append(f"--max_iterations={(sweep_opts or {}).get('max_iterations') or 3000}")
        if abs_ckpt:
            cmd += ["--resume", f"--checkpoint={abs_ckpt}"]
        if run_name:
            cmd.append(f"--run_name={run_name}")
        if headless:
            cmd.append("--headless")
        has_video_watcher = os.path.exists(os.path.join(module_path, "scripts", "rsl_rl", "video_watcher.py"))
        if video and not has_video_watcher:
            cmd += ["--video", "--video_length=200", "--video_interval=5000"]
        source_path = os.path.abspath(os.path.join(module_path, "source", rsl_rl_package(module_path)))
        env["PYTHONPATH"] = f"{source_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else source_path
        start_ts = time.time()
        watcher = start_auto_eval_watcher(log_root, start_ts, robot_key, auto_eval, env) if auto_eval else None
        video_watcher = start_video_watcher(module_path, log_root, start_ts, env) if video else None
        try:
            subprocess.run(cmd, env=env, cwd=module_path)
        except KeyboardInterrupt:
            print("\n[Launcher] Training interrupted by user.")
            stop_auto_eval_watcher(watcher)
            stop_auto_eval_watcher(video_watcher)
        if watcher and watcher.poll() is None:
            print("[Launcher] Background evaluation continues until pending checkpoints are done.")
        if video_watcher and video_watcher.poll() is None:
            print("[Launcher] The video watcher records the last checkpoint, then exits.")

    elif action == "train":
        script_path = os.path.join("scripts", "skrl", "train.py")
        log_root = os.path.join(module_path, "logs", "skrl", "quadruped_direct")
        
        if isinstance(training_phase, list):
            segments = training_phase
        else:
            segments = [training_phase] if training_phase else [""]
            
        current_ckpt = abs_ckpt
        
        for seg_idx, segment in enumerate(segments):
            if len(segments) > 1:
                print("\n" + "=" * 50)
                print(f"Executing Curriculum Segment {seg_idx + 1}/{len(segments)}: {segment}")
                print("=" * 50 + "\n")
                
            seg_env = env.copy()
            if segment:
                seg_env["QUADRUPED_TRAINING_PHASE"] = segment
                
            cmd = [sys.executable, script_path, "--task=Template-Quadruped-Direct-v0"]
            if num_envs:
                cmd.append(f"--num_envs={num_envs}")
            if current_ckpt:
                cmd.append(f"--checkpoint={current_ckpt}")
            if headless:
                cmd.append("--headless")
            if video:
                cmd.append("--video")
                cmd.append("--video_length=200")
                cmd.append("--video_interval=5000")
                
            target_run_name = run_name
            if len(segments) > 1 and run_name:
                target_run_name = f"{run_name}_{segment}"
            elif len(segments) > 1 and not run_name and segment:
                target_run_name = segment
                
            if target_run_name:
                cmd.append(f"agent.agent.experiment.experiment_name={target_run_name}")
                
            start_ts = time.time()
            existing_dirs = set(os.listdir(log_root)) if os.path.exists(log_root) else set()
            # One watcher per segment: it latches onto the run folder this segment creates, and is
            # stopped below before rename_latest_run_dir moves that folder out from under it.
            watcher = start_auto_eval_watcher(log_root, start_ts, robot_key, auto_eval, seg_env) \
                if auto_eval else None
            try:
                res = subprocess.run(cmd, env=seg_env, cwd=module_path)
            except KeyboardInterrupt:
                print("\n[Launcher] Training interrupted by user.")
                break
            finally:
                stop_auto_eval_watcher(watcher)
                
            renamed_path = rename_latest_run_dir(log_root, start_ts, target_run_name, existing_dirs=existing_dirs)
            next_ckpt = find_highest_step_checkpoint(renamed_path) if renamed_path else None
            
            if res.returncode != 0:
                if not next_ckpt:
                    print(f"\n[Launcher] Training segment '{segment}' exited with return code {res.returncode} without generating valid checkpoints. Aborting chain.")
                    break
                else:
                    print(f"\n[WARNING] Training segment '{segment}' exited with return code {res.returncode} (likely during Isaac Sim/carb shutdown cleanup), but successfully saved checkpoints ({os.path.basename(next_ckpt)}). Continuing chain...")
            
            if seg_idx < len(segments) - 1:
                if not next_ckpt:
                    print(f"[ERROR] Could not find any valid checkpoint in '{renamed_path}' to continue curriculum. Aborting chain.")
                    break
                current_ckpt = os.path.abspath(next_ckpt)

    elif action == "isaac_lab":
        script_path = os.path.join("scripts", "skrl", "play.py")
        cmd = [sys.executable, script_path, "--task=Template-Quadruped-Direct-v0"]
        if num_envs:
            cmd.append(f"--num_envs={num_envs}")
        if ckpt:
            cmd.append(f"--checkpoint={abs_ckpt}")
        if headless:
            cmd.append("--headless")
        subprocess.run(cmd, env=env, cwd=module_path)

    elif action in ("eval_policy", "mujoco", "gazebo", "isaac_sim", "real_deploy", "real_telemetry", "mujoco_twin", "gazebo_twin", "rviz", "foxglove", "console", "teleop_keyboard", "teleop_joy", "teleop_sweep", "sweep_report", "test_joints", "calibrate_joints", "plotjuggler", "mcap_record", "mcap_replay_rosbag", "mcap_replay_interactive", "rqt_graph", "tf2_tree", "nav", "lio", "cameras", "discovery_server", "llm_agent", "agent_trial"):
        # Unified Driver Pipeline
        isaac_python = os.path.expanduser("~/env_isaacsim/bin/python")
        sys_python = sys.executable
        mcp_proc = None
        if action not in ("sweep_report", "discovery_server", "llm_agent"):
            env = workspace_env(env)

        if action == "eval_policy":
            cmd = ros2_launch("eval.launch.py", robot=robot_key, checkpoint=abs_ckpt,
                              obs_dim=obs_dim, headless=headless, use_estimator=use_estimator)
        elif action == "isaac_sim":
            cmd = ros2_launch("isaac_sim.launch.py", python=isaac_python, robot=robot_key, checkpoint=abs_ckpt,
                              obs_dim=obs_dim, use_estimator=use_estimator)
        elif action == "mujoco":
            cmd = ros2_launch("mujoco.launch.py", robot=robot_key, checkpoint=abs_ckpt,
                              obs_dim=obs_dim, headless=headless, use_estimator=use_estimator,
                              no_ground_truth=no_ground_truth)
            if no_ground_truth:
                print("[Launcher] Ground truth withheld: MuJoCo will see what the robot sees.")
        elif action in ("mujoco_twin", "gazebo_twin"):
            cmd = ros2_launch("twin.launch.py", robot=robot_key, sim=action.split("_")[0],
                              use_estimator=use_estimator, ghost=show_ghost)
        elif action == "rviz":
            cmd = ros2_launch("tools.launch.py", tool="rviz")
        elif action == "console":
            cmd = ros2_run("quadruped_operator", "console", f"--robot={robot_key}")
            if use_estimator:
                cmd.append("--use_estimator")
        elif action == "gazebo":
            cmd = ros2_launch("gazebo.launch.py", robot=robot_key, checkpoint=abs_ckpt,
                              obs_dim=obs_dim, use_estimator=use_estimator, headless=headless,
                              world="nav" if terrain_cfg.startswith("nav") else "scene",
                              spawn="random" if terrain_cfg == "nav_random" else "0,0,0")
        elif action in ["real_deploy", "real_telemetry"]:
            sdk_iface = sdk_network_interface()
            if sdk_iface:
                print(f"[Launcher] Unitree SDK bound to interface: {sdk_iface}")
            cmd = ros2_launch("real.launch.py", robot=robot_key, obs_dim=obs_dim,
                              interface=sdk_iface or "",
                              checkpoint=abs_ckpt if action == "real_deploy" else "")

        elif action == "teleop_keyboard":
            # teleop_twist_keyboard's velocity keys plus the Walk These Ways gait commands.
            cmd = ros2_run("quadruped_operator", "keyboard_teleop")
            
        elif action == "teleop_joy":
            print("[Launcher] Starting gait teleop (right stick up/down: pitch, D-pad: gait / step frequency, LT/RT: duty)...")
            cmd = ros2_launch("joy.launch.py")

        elif action == "teleop_sweep":
            cmd = ros2_launch("sweep.launch.py", robot=robot_key, checkpoint=abs_ckpt,
                              walk_s=sweep_opts.get("walk_s", "10"), ramp_s=sweep_opts.get("ramp_s", "0"),
                              axes=sweep_opts.get("axes", "x,y,yaw"),
                              max_lin_speed=sweep_opts.get("max_lin_speed", "0.5"),
                              max_yaw_rate=sweep_opts.get("max_yaw_rate", "1.0"),
                              walk_m=sweep_opts.get("walk_m", "0"))

        elif action == "sweep_report":
            bridge_script = os.path.abspath(os.path.join("Tools", "sweep_report.py"))
            cmd = [sys_python, bridge_script] + list(sweep_opts.get("recordings", []))

        elif action in ("test_joints", "calibrate_joints"):
            cmd = ros2_run("quadruped_real", action)
            sdk_iface = sdk_network_interface()
            if sdk_iface:
                cmd.append(f"--interface={sdk_iface}")
        
        elif action in ("plotjuggler", "foxglove"):
            cmd = ros2_launch("tools.launch.py", tool=action)

        elif action == "discovery_server":
            # Replaces multicast discovery, which the robot's WiFi AP drops.
            # Must be running before any node that has ROS_DISCOVERY_SERVER set,
            # otherwise discovery fails outright instead of falling back.
            host, _, port = discovery_server_address().partition(":")
            addrs = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()
            if host not in addrs:
                print(f"\n[WARNING] {host} is not an address on this machine ({' '.join(addrs) or 'none found'}).")
                print("          fast-discovery-server can only bind to a local address.")
                print("          On the robot this means the WiFi AP is not up yet.\n")
            cmd = ["fast-discovery-server", "-i", "0", "-l", host, "-p", port or "11811"]

        elif action in ("rqt_graph", "tf2_tree"):
            cmd = ros2_launch("tools.launch.py", tool=action)

        elif action == "nav":
            # Needs the robot running (Gazebo nav world or the real Go2) on the same ROS domain.
            cmd = ros2_launch("nav.launch.py", sim=not IS_ROBOT, rviz=not IS_ROBOT, map=sweep_opts.get("map", ""),
                              initial_pose=sweep_opts.get("initial_pose", "0,0,0"),
                              auto_localize=sweep_opts.get("auto_localize", True))

        elif action == "cameras":
            # Needs the robot running (real driver, or Gazebo's nav world for sim).
            cmd = ros2_launch("camera.launch.py", sim=sweep_opts.get("sim", False), only=sweep_opts.get("only"),
                              interface=None if sweep_opts.get("sim") else sdk_network_interface(),
                              check=sweep_opts.get("check", False), check_camera=sweep_opts.get("check_camera"),
                              detect=sweep_opts.get("detect", False), classes=sweep_opts.get("classes"),
                              map_objects=sweep_opts.get("map_objects", False))

        elif action == "llm_agent":
            # find_something and go_to_place on the agent's model and context: one model loaded, not two (on the robot two do not fit).
            mcp_proc = start_mcp_server(sweep_opts.get('url', 'http://127.0.0.1:8765/mcp'), env,
                                        "--ollama=http://localhost:11434",
                                        f"--vlm_model={sweep_opts.get('model', 'qwen3vl-2b-gpu')}",
                                        f"--vlm_ctx={sweep_opts.get('ctx', '8192' if IS_ROBOT else '32768')}")
            cmd = [sys_python, os.path.abspath(os.path.join("Tools", "llm_host.py")), "--app"]
            cmd += [f"--mcp={sweep_opts.get('url', 'http://127.0.0.1:8765/mcp')}",
                    f"--model={sweep_opts.get('model', 'qwen3.8:27b')}", f"--minutes={sweep_opts.get('minutes', '10')}",
                    f"--ctx={sweep_opts.get('ctx', '8192' if IS_ROBOT else '32768')}"]

        elif action == "agent_trial":
            o = sweep_opts
            # The vision model is the agent's model, as with [A] (THOR_TESTS.md: one model loaded).
            mcp_proc = start_mcp_server(o["url"], env, "--ollama=http://localhost:11434", f"--vlm_model={o['model']}",
                                        f"--vlm_ctx={o['ctx']}")
            # The name at run time, so [0] Repeat gives the next trial of the same task.
            name = next_trial_name(o["task_id"], o["model"] + ("-think" if o.get("think") else ""))
            print(f"[Launcher] Trial {name}: {o['prompt']}")
            cmd = [sys_python, os.path.join(REPO_DIR, "Tools", "thor_trial.py"), name, o["prompt"],
                   f"--model={o['model']}", f"--ctx={o['ctx']}", f"--minutes={o['minutes']}",
                   f"--max_calls={o['max_calls']}", f"--task_id={o['task_id']}", f"--criterion={o['success']}",
                   f"--mcp={o['url']}"] + (["--lidar"] if o.get("lidar") else []) + (["--think"] if o.get("think") else [])
            # Nav2 and the cameras as [N] and [I] start them: Gazebo on a PC, the real Go2 on the robot.
            cmd += ["--sim"] if not IS_ROBOT else [f"--interface={sdk_network_interface() or ''}"]
            if o.get("map"):
                cmd += [f"--map={o['map']}", f"--initial_pose={o.get('initial_pose') or '0,0,0'}"]

        elif action == "lio":
            # Needs the real driver running (its real_sensors publishes the lidar and its IMU).
            cmd = ros2_launch("lio.launch.py", save=sweep_opts.get("save", False), voxel=sweep_opts.get("voxel"))

        elif action == "mcap_record":
            cmd = ros2_launch("record.launch.py", path=os.path.abspath(run_name), lidar=sweep_opts.get("lidar", False),
                              camera=sweep_opts.get("camera", sweep_opts.get("lidar", False)))
        elif action == "mcap_replay_rosbag":
            cmd = [
                "ros2", "bag", "play",
                os.path.abspath(run_name)
            ]
        elif action == "mcap_replay_interactive":
            cmd = ros2_run("quadruped_operator", "mcap_tool", "--replay", os.path.abspath(run_name))

        # Check if we should auto-record this session
        record_proc = None

        if action in ("isaac_sim", "mujoco", "gazebo", "mujoco_twin", "real_deploy", "eval_policy") and cmd[:2] == ["ros2", "launch"]:
            cmd.append(f"reward:={str(START_REWARD_ESTIMATOR).lower()}")
            if START_REWARD_ESTIMATOR and abs_ckpt:
                ckpt_dir = os.path.dirname(abs_ckpt)
                config_path = os.path.join(ckpt_dir, "training_phases.yaml")
                if os.path.exists(config_path):
                    cmd.append(f"reward_config:={config_path}")

                # Also tell it which phase the checkpoint finished under. Without this the node
                # falls back to its 'phase1' default and scores a phase6 policy against phase1
                # scales (vel_tracking_sigma_exp 0.0 vs 2.0, ang_vel_xy_l2 -0.05 vs -0.15, ...),
                # so every reward it publishes is quietly for the wrong phase.
                phase_name = resolve_checkpoint_phase(ckpt_dir) or os.environ.get(
                    "QUADRUPED_TRAINING_PHASE", ""
                )
                if phase_name:
                    cmd.append(f"reward_phase:={phase_name}")
                    print(f"[Launcher] Reward estimator phase: {phase_name}")

        if record_session:
            record_dir = "Mcap/Recordings"
            try:
                with open(CONFIG_PATH, 'r') as f:
                    cfg_data = yaml.safe_load(f)
                    record_dir = cfg_data.get("logging", {}).get("record_dir", "Mcap/Recordings")
            except Exception:
                pass
            os.makedirs(record_dir, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            mcap_filename = os.path.join(record_dir, f"run_{action}_{timestamp}")
            abs_mcap = os.path.abspath(mcap_filename)
            
            print(f"\n[Launcher] Auto-recording enabled. Saving to: {mcap_filename}")

        if record_session and records_itself(cmd):
            cmd += ["record:=true", f"record_path:={abs_mcap}"]
        elif record_session:
            record_cmd = [
                "ros2", "bag", "record",
                "-a",
                "-s", "mcap",
                "-o", abs_mcap
            ]
            # Start recorder in background
            record_proc = subprocess.Popen(record_cmd, env=env)
            time.sleep(0.5)

        try:
            run_foreground(cmd, env)
        finally:
            stop_mcp_server(mcp_proc)
            if record_proc is not None:
                print("\n[Launcher] Stopping background MCAP recorder...")
                record_proc.terminate()
                try:
                    record_proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    record_proc.kill()
                print("[Launcher] Background recorder terminated cleanly.")

if __name__ == "__main__":
    main()

# a1agent

A small Python coding agent for an [Oracle Cloud Always Free](https://www.oracle.com/cloud/free/) Ampere A1 virtual machine (ARM64, 2 OCPU, 12 GB RAM, Ubuntu 22.04). It queues tasks, calls a free OpenAI-compatible model (Groq or OpenRouter), runs commands in a workspace, and stores the transcript in SQLite. A keep-alive thread holds about 2.5 GB of RAM and writes a heartbeat so the VM does not sit idle.

The service is one process. It does not listen on a port.

## How it fits in 12 GB

| Piece | Memory |
| --- | --- |
| Ubuntu and ssh | about 0.5–1 GB |
| Docker, if you use it | about 0.3 GB |
| Agent process, including the default 2560 MB buffer | about 2.7 GB |
| One coding task | usually under 0.5 GB |

That leaves several gigabytes free. Run one worker. A second worker is refused, because it would allocate the buffer again.

## Layout

```
src/a1agent/
  cli.py          enqueue, worker, run, status, tasks, show, cancel, retry
  loop.py         model turn, tool call, repeat until finish
  model.py        Groq, OpenRouter, OpenAI-compatible HTTP, and a mock
  sandbox.py      workspace file tools and shell commands
  store.py        SQLite queue and transcript
  keepalive.py    resident RAM buffer and heartbeat
  worker.py       claim tasks until stopped
  entrypoint.py   drop root inside the container
bin/a1            docker compose exec wrapper
deploy/a1agent.service
```

A task is a prompt plus a workspace directory. The worker claims one queued task at a time. The model can `list_dir`, `read_file`, `write_file`, `run_command`, and `finish`. Each step is stored. Finished tasks older than 30 days are deleted when the worker starts, and again about once a day.

## Create the Oracle VM

1. In the Oracle Cloud console, go to **Compute → Instances → Create instance**.
2. Image: **Canonical Ubuntu 22.04** (the aarch64 image). Confirm the shape picker says Ampere.
3. Shape: **VM.Standard.A1.Flex**. Set **2 OCPU** and **12 GB** memory. That is the whole Always Free A1 quota for one account, so do not leave another A1 instance running.
4. Networking: use a VCN with a public IPv4 address if you will SSH from home. In the security list, allow TCP 22 from your IP. Do not open other ports.
5. Add your SSH public key and create the instance.

A1 capacity in a region is often full. If create fails with an out-of-capacity error, try another availability domain, try again later, or terminate any half-created instance so it does not hold the quota.

```bash
ssh ubuntu@<public-ip>
```

## Install Docker and run the agent

On the VM:

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl git python3 python3-venv python3-pip docker.io
sudo systemctl enable --now docker
sudo apt-get install -y docker-compose-v2
sudo usermod -aG docker "$USER"
```

Log out and back in so the `docker` group applies. If `docker-compose-v2` is not in your Ubuntu archive, install the Compose plugin from [Docker's install guide](https://docs.docker.com/engine/install/ubuntu/) and use the `docker compose` command below.

```bash
git clone https://origin.cursor.com/git/vickey-kapoor/oci-agent-runtime.git a1agent
cd a1agent
cp .env.example .env
mkdir -p data
docker compose up -d --build
docker image inspect a1agent:local --format '{{.Architecture}}'
uname -m
```

`uname -m` prints `aarch64`. The image architecture prints `arm64`. The Dockerfile uses `python:3.12-slim-bookworm`, which is published for both arm64 and amd64. Build on the VM. Do not pass `--platform linux/amd64`; that emulates the wrong architecture and wastes the 2 OCPUs.

### Prove it with the mock provider

`.env.example` sets `A1_LLM_PROVIDER=mock`. The mock does not call a network API. It runs `echo a1agent-ok` in the sandbox and records the output. Leave the worker up, then:

```bash
./bin/a1 status
./bin/a1 enqueue "Add hello.py that prints hello"
./bin/a1 tasks
./bin/a1 show <task-id>
docker compose logs -f agent
```

`status` shows queue counts and a keepalive heartbeat. `free -h` on the host should show roughly 3 GB used once the buffer is allocated. `docker ps` should show the container as healthy after the first heartbeat (the healthcheck waits through a 120 second start period).

`bin/a1` runs the command as the `agent` user inside the container. Task files under `data/` are owned by uid 1000 and are world-readable. To edit one on the host:

```bash
sudo chown -R "$USER" data/workspaces
```

### Switch to Groq or OpenRouter

Edit `.env`. Do not commit it. `docker compose config` prints the expanded file, including the key, so do not paste that output into a ticket or chat.

Groq free tier, checked against Groq's docs in December 2026:

```bash
A1_LLM_PROVIDER=groq
GROQ_API_KEY=<key from https://console.groq.com/keys>
# optional, harder tasks:
# A1_LLM_MODEL=openai/gpt-oss-120b
```

The default model is `openai/gpt-oss-20b`. `llama-3.3-70b-versatile` was removed from Groq's free tier on 16 August 2026. The free plan's published budget for these models is about 30 requests per minute, 1000 per day, and 8000 tokens per minute. The client asks Groq for low reasoning effort so a coding turn is less likely to spend that token budget on hidden reasoning. Confirm the current model id and limits at [Groq models](https://console.groq.com/docs/models) and [Groq rate limits](https://console.groq.com/docs/rate-limits).

OpenRouter, free models only:

```bash
A1_LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=<key from https://openrouter.ai/settings/keys>
# optional, pin one free model instead of the router:
# A1_LLM_MODEL=openai/gpt-oss-120b:free
```

The default model is `openrouter/free`, a router that stays on free models and keeps models that support tool calling. `:free` variants are about 20 requests per minute and 50 per day. This agent sends a single model id and does not configure a paid fallback. A fallback to a paid model is billed. Model ids change; check [openrouter/free](https://openrouter.ai/openrouter/free).

Then recreate the container so it reads the new environment:

```bash
docker compose up -d
./bin/a1 status
./bin/a1 enqueue "Create hello.py that prints hello and add a one-line README"
```

Eight model turns is the default (`A1_MAX_STEPS`). On OpenRouter's free daily cap, a few tasks can use the whole day. Groq's tighter limit is tokens per minute; a 429 is retried with backoff, then the task is marked failed and can be retried.

## Day to day

```bash
./bin/a1 enqueue "Describe the change"
./bin/a1 tasks
./bin/a1 tasks --status queued
./bin/a1 show <id-or-prefix>
./bin/a1 cancel <id>          # queued tasks stop; a running task stops between model calls
./bin/a1 retry <id>           # new task, same prompt and workspace
./bin/a1 recover              # requeue tasks left running by a crash
./bin/a1 prune --days 30
docker compose logs -f agent
docker compose restart agent
```

`a1agent run "..."` processes one task in the foreground and does not allocate the keepalive buffer. If the worker is already running, `run` only enqueues, so it will not start a second buffer.

While you are away, leave the container up. `restart: unless-stopped` brings it back after a reboot of the VM. In-flight work is claimed again on the next start (at-least-once). A task that crashes more than `A1_MAX_RECOVER_ATTEMPTS` times (default 3) is marked failed instead of looping forever.

## Run without Docker

This uses less RAM than the Docker daemon. Python 3.10 on Ubuntu 22.04 is enough.

```bash
sudo adduser --disabled-password --gecos "" agent
sudo mkdir -p /opt/a1agent
sudo rsync -a --exclude .venv --exclude data ./ /opt/a1agent/
sudo python3 -m venv /opt/a1agent/.venv
sudo /opt/a1agent/.venv/bin/pip install /opt/a1agent
sudo cp .env /opt/a1agent/.env
sudo chown -R agent:agent /opt/a1agent
sudo chmod 600 /opt/a1agent/.env
sudo cp deploy/a1agent.service /etc/systemd/system/a1agent.service
sudo systemctl daemon-reload
sudo systemctl enable --now a1agent
sudo journalctl -u a1agent -f
```

Enqueue as the agent user so the database stays owned by the service:

```bash
sudo -u agent /opt/a1agent/.venv/bin/a1agent enqueue "Create hello.py that prints hello"
sudo -u agent /opt/a1agent/.venv/bin/a1agent tasks
```

The systemd unit's `EnvironmentFile` does not understand shell quotes. Keep `.env` values unquoted, as in `.env.example`.

## Keep-alive and idle reclamation

Oracle can reclaim an Always Free instance that stays idle. The policy is Oracle's and can change. This process does two things about that:

- It allocates a non-zero RAM buffer (`A1_KEEPALIVE_MB`, default 2560, about 2.5 GiB) and keeps it resident. A zero-filled allocation can stay virtual and not count as used memory, so the buffer is filled.
- Every `A1_KEEPALIVE_INTERVAL` seconds (default 300) it dirties a 1 MB window of that buffer, hashes it, and atomically rewrites `keepalive.json`.

Inside Docker, `mem_limit` and `memswap_limit` are both 8g. The cap stays above the buffer, and matching the swap limit keeps Docker from paging the buffer out. If you also add host swap, set `vm.swappiness=10` so the buffer is not the first thing the kernel writes out. Do not set `A1_KEEPALIVE_MB` above 3072 on this VM unless you have measured what else is running. Values above 8192 are rejected. If the allocation fails, the process retries smaller sizes down to 256 MB and logs the size it actually holds.

Check it:

```bash
./bin/a1 status
# keepalive: running=True buffer_mb=2560 ...
free -h
```

The heartbeat file is `/data/keepalive.json` in the container and `data/keepalive.json` on the host. The container is marked healthy while that file says the loop is running and the timestamp is fresh. Health does not restart a wedged process by itself; `restart: unless-stopped` restarts it when the process exits. A crash mid-task leaves the task `running`, and the next start requeues it.

This is best-effort. Oracle can still remove an instance for capacity, quota, or a policy change. Copy `data/` (the SQLite database and workspaces) off the VM if the work matters. The disk is deleted with the instance.

## Sandbox

`A1_SANDBOX=subprocess` (the default) runs `sh -c` with the task directory as the current directory and home. File tools cannot read or write outside that directory, including through a symlink. The child environment keeps `PATH` and locale and drops variables whose names are not on a short allowlist, so a command does not see `GROQ_API_KEY` or `OPENROUTER_API_KEY` in `os.environ`. Commands time out (`A1_COMMAND_TIMEOUT`, default 60 seconds) and get a 512 MB file-size ulimit. A short denylist refuses `shutdown` / `reboot`, `mkfs`, `dd of=/dev/...`, a fork bomb, and `rm` of the filesystem root or of a path outside the workspace.

That denylist is not a jail. A shell can still reach the rest of the machine as the `agent` user. Run prompts you trust.

`A1_SANDBOX=docker` runs each command in `docker run --rm --network none` with only the workspace mounted. File tools still use the host workspace. The default Compose file does not mount the Docker socket. To use this mode, install Docker on the host (or mount the socket knowingly; the socket is root-equivalent) and set:

```bash
A1_SANDBOX=docker
A1_DOCKER_IMAGE=python:3.12-slim-bookworm
```

## Configuration

| Variable | Default | Role |
| --- | --- | --- |
| `A1_LLM_PROVIDER` | `mock` | `mock`, `groq`, `openrouter`, or `openai` |
| `A1_LLM_BASE_URL` | provider default | OpenAI-compatible base, without `/chat/completions` |
| `A1_LLM_MODEL` | provider default | Groq: `openai/gpt-oss-20b`. OpenRouter: `openrouter/free` |
| `A1_LLM_API_KEY` | empty | Used first if set |
| `GROQ_API_KEY` / `OPENROUTER_API_KEY` / `OPENAI_API_KEY` | empty | Provider keys |
| `A1_GROQ_REASONING_EFFORT` | `low` | `off`, `low`, `medium`, or `high` |
| `A1_KEEPALIVE_MB` | `2560` | Resident buffer. `0` keeps the heartbeat and holds no RAM |
| `A1_KEEPALIVE_INTERVAL` | `300` | Seconds between heartbeats |
| `A1_MAX_STEPS` | `8` | Model rounds per task |
| `A1_MAX_TOKENS` | `2048` | Completion cap per call |
| `A1_COMMAND_TIMEOUT` | `60` | Seconds per shell command |
| `A1_SANDBOX` | `subprocess` | `subprocess` or `docker` |
| `A1_RETAIN_DAYS` | `30` | How long finished tasks stay in SQLite |
| `A1_MAX_RECOVER_ATTEMPTS` | `3` | Crashes before a task is failed |
| `A1_DATA_DIR` | `./data` | Database, workspaces, heartbeat, pidfile |

Empty values fall through to the default. The process environment wins over `.env`.

## Develop and test

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Tests use the mock model and a 1 MB buffer. They do not call Groq or OpenRouter. `pytest` reads `pythonpath = src` from `pyproject.toml`.

A local loop, still with the mock and a tiny buffer:

```bash
export A1_LLM_PROVIDER=mock A1_KEEPALIVE_MB=1 A1_DATA_DIR=./data
a1agent enqueue "say hello"
a1agent worker --once
a1agent tasks
```

Do not run that `worker` command on the 12 GB VM with the default `A1_KEEPALIVE_MB` if a worker is already up. The pidfile blocks the second process.

## Limitations

- One task at a time, and one worker. That matches 2 OCPU. It is not a cluster and it has no web UI.
- The subprocess sandbox is a workspace, timeout, and environment scrub for prompts you trust. The Docker sandbox is the stronger option and is off by default. The destructive-command list is easy to bypass with shell indirection.
- Free-tier tool calling varies by model. The client accepts native tool calls, JSON printed in the reply, and a one-time retry without tools when the provider returns HTTP 400. Some models will still wander or stop early. Raising `A1_MAX_STEPS` spends more of the daily free quota.
- Execution is at-least-once. A kill during a command can run that command again after restart, up to the recover limit.
- The keep-alive is best-effort against idle reclamation. It does not reserve the VM if the account is over quota or Oracle changes the rule. The buffer is real RAM.
- Groq's free tier is about 8000 tokens per minute on the default models, and OpenRouter `:free` routes are about 50 requests per day. A long transcript can fail with 429 even though the retry logic runs. Model ids go stale; the defaults are the ones documented above as of December 2026.
- State lives in `data/` on the instance disk. If Oracle deletes the instance, that disk goes with it.
- The agent edits files and runs shell commands in the workspace. It does not open a browser, push git remotes, or talk to GitHub.
- There is no authentication. Anyone who can SSH to the VM can enqueue a task that runs as the `agent` user.

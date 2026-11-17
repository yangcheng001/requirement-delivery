#!/usr/bin/env bash
env >> /home/yangcheng/aisbench/benchmark/agentx_e2e_runs/nightly_20261114_104638/B20_params_injection/agentx_child_env.txt
exec /home/yangcheng/miniforge3/envs/agentx/bin/python -m agentx_cli "$@"

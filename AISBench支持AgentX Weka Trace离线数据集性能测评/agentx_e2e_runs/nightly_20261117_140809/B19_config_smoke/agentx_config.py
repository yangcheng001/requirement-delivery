work_dir = '/home/yangcheng/aisbench/benchmark/agentx_e2e_runs/nightly_20261117_140809/B19_config_smoke'
models = [{'abbr': 'qwen3.8', 'model': 'qwen3.8', 'url': 'http://127.0.0.1:8000', 'endpoint': '/v1/chat/completions', 'path': '/mnt/weight/Qwen3.8-27B-w8a8'}]
datasets = [{'abbr': 'weka_trace', 'args': {'concurrency': 1, 'run_mode': 'smoke', 'duration': 60.0, 'trace_limit': 4, 'variant': '256k', 'dataset_path': '/home/yangcheng/hf_cache/cc-traces-weka-062126-256K', 'agentx_python': '/home/yangcheng/miniforge3/envs/agentx/bin/python'}}]
summarizer = dict(attr='agentx')

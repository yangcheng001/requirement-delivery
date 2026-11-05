cli_args=dict(
    {'agent': None,
    'agent_api_key': None,
    'agent_dataset_path': None,
    'agent_deps': None,
    'agent_env': None,
    'agent_import_path': None,
    'agent_kwarg': None,
    'api_base': None,
    'api_key': None,
    'batch_size': 50,
    'cfg_time_str': '20261026_123007',
    'config': None,
    'config_dir': 'configs',
    'custom_dataset_data_type': None,
    'custom_dataset_infer_method': None,
    'custom_dataset_meta_path': None,
    'custom_dataset_path': None,
    'dataset': None,
    'datasets': [
        'synthetic_gen_tokenid',
        ],
    'debug': False,
    'delete/__no_delete': None,
    'dir_time_str': '20261026_123007',
    'disable_verification': None,
    'dry_run': False,
    'dump_eval_details': False,
    'dump_extract_rate': False,
    'env_file': None,
    'environment': None,
    'exclude_task_name': None,
    'extra_docker_compose': None,
    'force_build/__no_force_build': None,
    'generation_kwargs': dict(
        ignore_eos=True,
        temperature=0.01),
    'host_ip': '127.0.0.1',
    'host_network': None,
    'host_port': 8000,
    'include_task_name': None,
    'max_num_workers': 1,
    'max_out_len': 1024,
    'max_retries': None,
    'max_workers_per_gpu': 1,
    'merge_ds': False,
    'mode': 'perf',
    'model': None,
    'model_name': 'qwen3.8',
    'models': [
        'vllm_api_general_stream',
        ],
    'monitor_port': 0,
    'n_attempts': None,
    'n_concurrent': None,
    'n_tasks': None,
    'num_prompts': 50,
    'num_warmups': 16,
    'path': '/mnt/weight/Qwen3.8-27B-w8a8',
    'pressure': False,
    'pressure_time': 15,
    'purge_exception_cases': False,
    'quiet': None,
    'request_rate': 0.0,
    'response_anomaly': False,
    'response_anomaly_payload_retention': None,
    'retry': 2,
    'reuse': None,
    'search': False,
    'spec_decode': False,
    'summarizer': None,
    'timeout_multiplier': None,
    'trust_remote_code': True,
    'url': None,
    'work_dir': '/home/yangcheng/benchmark/outputs/aisbench_qwen38/cache80/20261026_115837/bs50',
    'yes': None})
datasets=[
    dict(abbr='synthetic',
        config=dict(
            RequestCount=64,
            TokenIdConfig=dict(
                PrefixLen=6554,
                RequestSize=8192),
            TrustRemoteCode=True,
            Type='tokenid'),
        eval_cfg=dict(
            evaluator=dict(
                type='ais_bench.benchmark.datasets.math.MATHEvaluator',
                version='v2'),
            pred_postprocessor=dict(
                type='ais_bench.benchmark.datasets.math.math_postprocess_v2')),
        infer_cfg=dict(
            inferencer=dict(
                type='ais_bench.benchmark.openicl.icl_inferencer.icl_gen_inferencer.GenInferencer'),
            prompt_template=dict(
                template='{question}',
                type='ais_bench.benchmark.openicl.icl_prompt_template.icl_prompt_template.PromptTemplate'),
            retriever=dict(
                prompt_template=dict(
                    template='{question}',
                    type='ais_bench.benchmark.openicl.icl_prompt_template.icl_prompt_template.PromptTemplate'),
                type='ais_bench.benchmark.openicl.icl_retriever.icl_zero_retriever.ZeroRetriever')),
        model_path='/mnt/weight/Qwen3.8-27B-w8a8',
        reader_cfg=dict(
            input_columns=[
                'question',
                ],
            output_column='answer',
            test_range='[:50]'),
        trust_remote_code=True,
        type='ais_bench.benchmark.datasets.synthetic.SyntheticDataset'),
    ]
infer=dict(
    partitioner=dict(
        out_dir='/home/yangcheng/benchmark/outputs/aisbench_qwen38/cache80/20261026_115837/bs50/20261026_123007/predictions/',
        type='ais_bench.benchmark.partitioners.naive.NaivePartitioner'),
    runner=dict(
        debug=False,
        max_num_workers=1,
        max_workers_per_gpu=1,
        task=dict(
            type='ais_bench.benchmark.tasks.openicl_api_infer.OpenICLApiInferTask'),
        type='ais_bench.benchmark.runners.local.LocalRunner'))
models=[
    dict(abbr='vllm-api-general-stream',
        api_key='',
        attr='service',
        batch_size=50,
        generation_kwargs=dict(
            ignore_eos=True,
            temperature=0.01),
        host_ip='127.0.0.1',
        host_port=8000,
        max_out_len=1024,
        model='qwen3.8',
        path='/mnt/weight/Qwen3.8-27B-w8a8',
        request_rate=0.0,
        retry=2,
        stream=True,
        trust_remote_code=True,
        type='ais_bench.benchmark.models.api_models.vllm_custom_api.VLLMCustomAPI',
        url='',
        use_timestamp=False),
    ]
response_anomaly=dict(
    enabled=False,
    msprobe_config_path=None,
    payload_retention='anomalies',
    payload_storage=dict(
        compression='zstd',
        compression_level=3,
        format='jsonl',
        rows_per_shard=2000))
summarizer=dict(
    calculator=dict(
        type='ais_bench.benchmark.calculators.default_perf_metric_calculator.DefaultPerfMetricCalculator'),
    type='ais_bench.benchmark.summarizers.default_perf.DefaultPerfSummarizer')
work_dir='/home/yangcheng/benchmark/outputs/aisbench_qwen38/cache80/20261026_115837/bs50/20261026_123007'
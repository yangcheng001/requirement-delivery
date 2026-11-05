CACHE_PREFIX_RATIO=0.8
GROUPS=[
    (
            8192,
            [
                    8,
                    ],
            ),
    ]
MAX_TOKENS=1024
MODEL_PATH='/mnt/weight/Qwen3.8-27B-w8a8'
WARMUP_HINT=16
base_models=[
    dict(abbr='qwen3.8-w8a8',
        api_key='',
        attr='service',
        batch_size=16,
        generation_kwargs=dict(
            ignore_eos=False,
            temperature=0.01),
        host_ip='127.0.0.1',
        host_port=8000,
        max_out_len=512,
        model='qwen3.8',
        path='',
        pred_postprocessor=dict(
            type='ais_bench.benchmark.utils.postprocess.model_postprocessors.extract_non_reasoning_content'),
        request_rate=0,
        retry=3,
        stream=False,
        trust_remote_code=False,
        type='ais_bench.benchmark.models.api_models.vllm_custom_api_chat.VLLMCustomAPIChat',
        url='',
        use_timestamp=False),
    ]
base_synthetic_datasets=[
    dict(abbr='synthetic',
        config=dict(
            RequestCount=10,
            TokenIdConfig=dict(
                PrefixLen=0,
                RequestSize=10),
            TrustRemoteCode=False,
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
                type='ais_bench.benchmark.openicl.icl_retriever.icl_zero_retriever.ZeroRetriever')),
        reader_cfg=dict(
            input_columns=[
                'question',
                ],
            output_column='answer'),
        type='ais_bench.benchmark.datasets.synthetic.SyntheticDataset'),
    ]
bs=8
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
    'batch_size': None,
    'cfg_time_str': '20261024_080232',
    'config': 'ais_bench/configs/performance_benchmark/qwen38_sweep_test.py',
    'config_dir': 'configs',
    'custom_dataset_data_type': None,
    'custom_dataset_infer_method': None,
    'custom_dataset_meta_path': None,
    'custom_dataset_path': None,
    'dataset': None,
    'datasets': None,
    'debug': False,
    'delete/__no_delete': None,
    'dir_time_str': '20261024_080232',
    'disable_verification': None,
    'dry_run': False,
    'dump_eval_details': False,
    'dump_extract_rate': False,
    'env_file': None,
    'environment': None,
    'exclude_task_name': None,
    'extra_docker_compose': None,
    'force_build/__no_force_build': None,
    'generation_kwargs': None,
    'host_ip': None,
    'host_network': None,
    'host_port': None,
    'include_task_name': None,
    'max_num_workers': 1,
    'max_out_len': None,
    'max_retries': None,
    'max_workers_per_gpu': 1,
    'merge_ds': False,
    'mode': 'perf',
    'model': None,
    'model_name': None,
    'models': None,
    'monitor_port': 0,
    'n_attempts': None,
    'n_concurrent': None,
    'n_tasks': None,
    'num_prompts': None,
    'num_warmups': 16,
    'path': None,
    'pressure': False,
    'pressure_time': 15,
    'purge_exception_cases': False,
    'quiet': None,
    'request_rate': None,
    'response_anomaly': False,
    'response_anomaly_payload_retention': None,
    'retry': None,
    'reuse': None,
    'search': False,
    'spec_decode': False,
    'summarizer': None,
    'timeout_multiplier': None,
    'trust_remote_code': None,
    'url': None,
    'work_dir': None,
    'yes': None})
conc_list=[
    8,
    ]
d=dict(
    abbr='syn-g0-i8192-bs8',
    config=dict(
        RequestCount=8,
        TokenIdConfig=dict(
            PrefixLen=6554,
            RequestSize=8192),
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
            type='ais_bench.benchmark.openicl.icl_retriever.icl_zero_retriever.ZeroRetriever')),
    model_path='/mnt/weight/Qwen3.8-27B-w8a8',
    reader_cfg=dict(
        input_columns=[
            'question',
            ],
        output_column='answer'),
    trust_remote_code=True,
    type='ais_bench.benchmark.datasets.synthetic.SyntheticDataset')
datasets=[
    dict(abbr='syn-g0-i8192-bs8',
        config=dict(
            RequestCount=8,
            TokenIdConfig=dict(
                PrefixLen=6554,
                RequestSize=8192),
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
            output_column='answer'),
        trust_remote_code=False,
        type='ais_bench.benchmark.datasets.synthetic.SyntheticDataset'),
    ]
gi=0
infer=dict(
    partitioner=dict(
        out_dir='outputs/default/20261024_080232/predictions/',
        type='ais_bench.benchmark.partitioners.naive.NaivePartitioner'),
    runner=dict(
        debug=False,
        max_num_workers=1,
        max_workers_per_gpu=1,
        task=dict(
            type='ais_bench.benchmark.tasks.openicl_api_infer.OpenICLApiInferTask'),
        type='ais_bench.benchmark.runners.local.LocalRunner'))
m=dict(
    abbr='qwen38-g0-i8192-bs8',
    api_key='',
    attr='service',
    batch_size=8,
    generation_kwargs=dict(
        ignore_eos=True,
        temperature=0.01),
    host_ip='127.0.0.1',
    host_port=8000,
    max_out_len=1024,
    model='qwen3.8',
    path='/mnt/weight/Qwen3.8-27B-w8a8',
    pred_postprocessor=dict(
        type='ais_bench.benchmark.utils.postprocess.model_postprocessors.extract_non_reasoning_content'),
    request_rate=0,
    retry=3,
    stream=True,
    trust_remote_code=False,
    type='ais_bench.benchmark.models.api_models.vllm_custom_api_chat.VLLMCustomAPIChat',
    url='',
    use_timestamp=False)
model_dataset_combinations=[
    dict(datasets=[
            dict(abbr='syn-g0-i8192-bs8',
                config=dict(
                    RequestCount=8,
                    TokenIdConfig=dict(
                        PrefixLen=6554,
                        RequestSize=8192),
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
                        type='ais_bench.benchmark.openicl.icl_retriever.icl_zero_retriever.ZeroRetriever')),
                model_path='/mnt/weight/Qwen3.8-27B-w8a8',
                reader_cfg=dict(
                    input_columns=[
                        'question',
                        ],
                    output_column='answer'),
                trust_remote_code=True,
                type='ais_bench.benchmark.datasets.synthetic.SyntheticDataset'),
            ],
        models=[
            dict(abbr='qwen38-g0-i8192-bs8',
                api_key='',
                attr='service',
                batch_size=8,
                generation_kwargs=dict(
                    ignore_eos=True,
                    temperature=0.01),
                host_ip='127.0.0.1',
                host_port=8000,
                max_out_len=1024,
                model='qwen3.8',
                path='/mnt/weight/Qwen3.8-27B-w8a8',
                pred_postprocessor=dict(
                    type='ais_bench.benchmark.utils.postprocess.model_postprocessors.extract_non_reasoning_content'),
                request_rate=0,
                retry=3,
                stream=True,
                trust_remote_code=False,
                type='ais_bench.benchmark.models.api_models.vllm_custom_api_chat.VLLMCustomAPIChat',
                url='',
                use_timestamp=False),
            ]),
    ]
models=[
    dict(abbr='qwen38-g0-i8192-bs8',
        api_key='',
        attr='service',
        batch_size=8,
        generation_kwargs=dict(
            ignore_eos=True,
            temperature=0.01),
        host_ip='127.0.0.1',
        host_port=8000,
        max_out_len=1024,
        model='qwen3.8',
        path='/mnt/weight/Qwen3.8-27B-w8a8',
        pred_postprocessor=dict(
            type='ais_bench.benchmark.utils.postprocess.model_postprocessors.extract_non_reasoning_content'),
        request_rate=0,
        retry=3,
        stream=True,
        trust_remote_code=False,
        type='ais_bench.benchmark.models.api_models.vllm_custom_api_chat.VLLMCustomAPIChat',
        url='',
        use_timestamp=False),
    ]
prefix_len=6554
req_size=8192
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
        stats_list=[
            'Average',
            'Min',
            'Max',
            'Median',
            'P75',
            'P90',
            'P99',
            ],
        type='ais_bench.benchmark.calculators.default_perf_metric_calculator.DefaultPerfMetricCalculator'),
    type='ais_bench.benchmark.summarizers.default_perf.DefaultPerfSummarizer')
work_dir='outputs/default/20261024_080232'
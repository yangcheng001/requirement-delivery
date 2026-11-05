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
    'batch_size': [
        8,
        16,
        32,
        ],
    'cfg_time_str': '20261103_121305',
    'config': None,
    'config_dir': 'configs',
    'custom_dataset_data_type': None,
    'custom_dataset_infer_method': None,
    'custom_dataset_meta_path': None,
    'custom_dataset_path': None,
    'dataset': None,
    'dataset_abbr': None,
    'datasets': [
        'synthetic_gen_string',
        ],
    'debug': False,
    'delete/__no_delete': None,
    'dir_time_str': '20261103_121305',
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
    'host_ip': '127.0.0.1',
    'host_network': None,
    'host_port': 8000,
    'include_task_name': None,
    'max_num_workers': 1,
    'max_out_len': None,
    'max_retries': None,
    'max_workers_per_gpu': 1,
    'merge_ds': False,
    'mode': 'perf',
    'model': None,
    'model_abbr': None,
    'model_name': 'qwen3.8',
    'models': [
        'vllm_api_stream_chat',
        ],
    'monitor_port': 0,
    'n_attempts': None,
    'n_concurrent': None,
    'n_tasks': None,
    'num_prompts': [
        8,
        16,
        32,
        ],
    'num_warmups': 1,
    'path': '/mnt/weight/Qwen3.8-27B-w8a8',
    'pressure': False,
    'pressure_time': 15,
    'purge_exception_cases': False,
    'quiet': None,
    'request_count': 32,
    'request_rate': None,
    'response_anomaly': False,
    'response_anomaly_payload_retention': None,
    'retry': None,
    'reuse': None,
    'search': False,
    'spec_decode': False,
    'stream': None,
    'string_config_input': dict(
        Method='uniform',
        Params=dict(
            MaxValue=200,
            MinValue=100)),
    'string_config_output': dict(
        Method='uniform',
        Params=dict(
            MaxValue=100,
            MinValue=50)),
    'summarizer': None,
    'timeout_multiplier': None,
    'tokenid_config_prefix_len': None,
    'tokenid_config_request_size': None,
    'trust_remote_code': None,
    'url': None,
    'use_timestamp': None,
    'work_dir': '/home/yangcheng/benchmark/output/sweep_b16',
    'yes': None})
datasets=[
    dict(abbr='synthetic',
        config=dict(
            RequestCount=32,
            StringConfig=dict(
                Input=dict(
                    Method='uniform',
                    Params=dict(
                        MaxValue=200,
                        MinValue=100)),
                Output=dict(
                    Method='uniform',
                    Params=dict(
                        MaxValue=100,
                        MinValue=50))),
            TrustRemoteCode=False,
            Type='string'),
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
                'max_out_len',
                ],
            output_column='answer',
            test_range='[:8]'),
        trust_remote_code=False,
        type='ais_bench.benchmark.datasets.synthetic.SyntheticDataset'),
    dict(abbr='synthetic',
        config=dict(
            RequestCount=32,
            StringConfig=dict(
                Input=dict(
                    Method='uniform',
                    Params=dict(
                        MaxValue=200,
                        MinValue=100)),
                Output=dict(
                    Method='uniform',
                    Params=dict(
                        MaxValue=100,
                        MinValue=50))),
            TrustRemoteCode=False,
            Type='string'),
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
                'max_out_len',
                ],
            output_column='answer',
            test_range='[:16]'),
        trust_remote_code=False,
        type='ais_bench.benchmark.datasets.synthetic.SyntheticDataset'),
    dict(abbr='synthetic',
        config=dict(
            RequestCount=32,
            StringConfig=dict(
                Input=dict(
                    Method='uniform',
                    Params=dict(
                        MaxValue=200,
                        MinValue=100)),
                Output=dict(
                    Method='uniform',
                    Params=dict(
                        MaxValue=100,
                        MinValue=50))),
            TrustRemoteCode=False,
            Type='string'),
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
                'max_out_len',
                ],
            output_column='answer',
            test_range='[:32]'),
        trust_remote_code=False,
        type='ais_bench.benchmark.datasets.synthetic.SyntheticDataset'),
    ]
infer=dict(
    partitioner=dict(
        out_dir='/home/yangcheng/benchmark/output/sweep_b16/20261103_121305/predictions/',
        type='ais_bench.benchmark.partitioners.naive.NaivePartitioner'),
    runner=dict(
        debug=False,
        max_num_workers=1,
        max_workers_per_gpu=1,
        sweep_cooldown_s=5,
        task=dict(
            type='ais_bench.benchmark.tasks.openicl_api_infer.OpenICLApiInferTask'),
        type='ais_bench.benchmark.runners.local.LocalRunner'))
model_dataset_combinations=[
    dict(datasets=[
            dict(abbr='synthetic',
                config=dict(
                    RequestCount=32,
                    StringConfig=dict(
                        Input=dict(
                            Method='uniform',
                            Params=dict(
                                MaxValue=200,
                                MinValue=100)),
                        Output=dict(
                            Method='uniform',
                            Params=dict(
                                MaxValue=100,
                                MinValue=50))),
                    TrustRemoteCode=False,
                    Type='string'),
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
                        'max_out_len',
                        ],
                    output_column='answer',
                    test_range='[:8]'),
                trust_remote_code=False,
                type='ais_bench.benchmark.datasets.synthetic.SyntheticDataset'),
            ],
        models=[
            dict(abbr='vllm-api-stream-chat-bs8',
                api_key='',
                attr='service',
                batch_size=8,
                generation_kwargs=dict(
                    ignore_eos=False,
                    temperature=0.01),
                host_ip='127.0.0.1',
                host_port=8000,
                max_out_len=512,
                model='qwen3.8',
                path='/mnt/weight/Qwen3.8-27B-w8a8',
                pred_postprocessor=dict(
                    type='ais_bench.benchmark.utils.postprocess.model_postprocessors.extract_non_reasoning_content'),
                request_rate=0,
                retry=2,
                stream=True,
                trust_remote_code=False,
                type='ais_bench.benchmark.models.api_models.vllm_custom_api_chat.VLLMCustomAPIChat',
                url='',
                use_timestamp=False),
            ]),
    dict(datasets=[
            dict(abbr='synthetic',
                config=dict(
                    RequestCount=32,
                    StringConfig=dict(
                        Input=dict(
                            Method='uniform',
                            Params=dict(
                                MaxValue=200,
                                MinValue=100)),
                        Output=dict(
                            Method='uniform',
                            Params=dict(
                                MaxValue=100,
                                MinValue=50))),
                    TrustRemoteCode=False,
                    Type='string'),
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
                        'max_out_len',
                        ],
                    output_column='answer',
                    test_range='[:16]'),
                trust_remote_code=False,
                type='ais_bench.benchmark.datasets.synthetic.SyntheticDataset'),
            ],
        models=[
            dict(abbr='vllm-api-stream-chat-bs16',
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
                path='/mnt/weight/Qwen3.8-27B-w8a8',
                pred_postprocessor=dict(
                    type='ais_bench.benchmark.utils.postprocess.model_postprocessors.extract_non_reasoning_content'),
                request_rate=0,
                retry=2,
                stream=True,
                trust_remote_code=False,
                type='ais_bench.benchmark.models.api_models.vllm_custom_api_chat.VLLMCustomAPIChat',
                url='',
                use_timestamp=False),
            ]),
    dict(datasets=[
            dict(abbr='synthetic',
                config=dict(
                    RequestCount=32,
                    StringConfig=dict(
                        Input=dict(
                            Method='uniform',
                            Params=dict(
                                MaxValue=200,
                                MinValue=100)),
                        Output=dict(
                            Method='uniform',
                            Params=dict(
                                MaxValue=100,
                                MinValue=50))),
                    TrustRemoteCode=False,
                    Type='string'),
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
                        'max_out_len',
                        ],
                    output_column='answer',
                    test_range='[:32]'),
                trust_remote_code=False,
                type='ais_bench.benchmark.datasets.synthetic.SyntheticDataset'),
            ],
        models=[
            dict(abbr='vllm-api-stream-chat-bs32',
                api_key='',
                attr='service',
                batch_size=32,
                generation_kwargs=dict(
                    ignore_eos=False,
                    temperature=0.01),
                host_ip='127.0.0.1',
                host_port=8000,
                max_out_len=512,
                model='qwen3.8',
                path='/mnt/weight/Qwen3.8-27B-w8a8',
                pred_postprocessor=dict(
                    type='ais_bench.benchmark.utils.postprocess.model_postprocessors.extract_non_reasoning_content'),
                request_rate=0,
                retry=2,
                stream=True,
                trust_remote_code=False,
                type='ais_bench.benchmark.models.api_models.vllm_custom_api_chat.VLLMCustomAPIChat',
                url='',
                use_timestamp=False),
            ]),
    ]
models=[
    dict(abbr='vllm-api-stream-chat-bs8',
        api_key='',
        attr='service',
        batch_size=8,
        generation_kwargs=dict(
            ignore_eos=False,
            temperature=0.01),
        host_ip='127.0.0.1',
        host_port=8000,
        max_out_len=512,
        model='qwen3.8',
        path='/mnt/weight/Qwen3.8-27B-w8a8',
        pred_postprocessor=dict(
            type='ais_bench.benchmark.utils.postprocess.model_postprocessors.extract_non_reasoning_content'),
        request_rate=0,
        retry=2,
        stream=True,
        trust_remote_code=False,
        type='ais_bench.benchmark.models.api_models.vllm_custom_api_chat.VLLMCustomAPIChat',
        url='',
        use_timestamp=False),
    dict(abbr='vllm-api-stream-chat-bs16',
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
        path='/mnt/weight/Qwen3.8-27B-w8a8',
        pred_postprocessor=dict(
            type='ais_bench.benchmark.utils.postprocess.model_postprocessors.extract_non_reasoning_content'),
        request_rate=0,
        retry=2,
        stream=True,
        trust_remote_code=False,
        type='ais_bench.benchmark.models.api_models.vllm_custom_api_chat.VLLMCustomAPIChat',
        url='',
        use_timestamp=False),
    dict(abbr='vllm-api-stream-chat-bs32',
        api_key='',
        attr='service',
        batch_size=32,
        generation_kwargs=dict(
            ignore_eos=False,
            temperature=0.01),
        host_ip='127.0.0.1',
        host_port=8000,
        max_out_len=512,
        model='qwen3.8',
        path='/mnt/weight/Qwen3.8-27B-w8a8',
        pred_postprocessor=dict(
            type='ais_bench.benchmark.utils.postprocess.model_postprocessors.extract_non_reasoning_content'),
        request_rate=0,
        retry=2,
        stream=True,
        trust_remote_code=False,
        type='ais_bench.benchmark.models.api_models.vllm_custom_api_chat.VLLMCustomAPIChat',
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
sweep_cooldown_s=5
work_dir='/home/yangcheng/benchmark/output/sweep_b16/20261103_121305'
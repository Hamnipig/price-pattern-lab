"""Price Pattern Lab — 한국 주식 가격 패턴 퀀트 모델 연구 도구."""
from .data import Dataset, load_dataset, list_datasets, make_sample_dataset, save_dataset
from .features import FeatureStore
from .strategy import default_spec, build_signals, GATES, TRIGGERS, RANK_FACTORS, EXITS
from .engine import backtest
from .metrics import perf_stats, split_stats, yearly, deflated_sharpe

__version__ = "0.1.0"
__fresh_import__ = True        # 새 프로세스에서 처음 읽힘 (_hotreload가 불필요한 재로딩을 건너뜀)

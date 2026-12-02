"""합성 샘플 데이터셋 생성 (실데이터 없이 대시보드·테스트 실행용)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ppl.data import make_sample_dataset, save_dataset, DATA_DIR

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else DATA_DIR
    ds = make_sample_dataset()
    save_dataset(ds, out)
    print("샘플 데이터 저장:", os.path.join(out, ds.name), ds.C.shape)

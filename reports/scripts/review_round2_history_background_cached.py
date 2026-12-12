"""Read NPZ arrays once before unchanged locked reconstruction arithmetic."""
import json
import review_round2_history_background as review


def main():
    original=review.reconstruct
    def materialized(data,arrays,old):
        # np.load otherwise decompresses the same feature array for each label.
        # Only storage access changes; the locked verifier performs all math.
        return original(data,{n:arrays[n] for n in arrays.files},{n:old[n] for n in old.files})
    review.reconstruct=materialized
    try:review.main()
    finally:review.reconstruct=original
    path=review.OUT/'verified_review.json';result=json.loads(path.read_text())
    result['execution_harness_sha256']=review.sha(__file__)
    review.write(path,result)


if __name__=='__main__':main()

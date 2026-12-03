"""Optional cross-question ARC batching for the existing downstream CLI."""
import argparse
import hashlib
from pathlib import Path
import sys

import eval_downstream as base


HERE = Path(__file__).resolve().parent


def batched_evaluator(evaluate_one, question_batch_size, score_questions):
    """Keep the original writer, lock and resume checks; cache one group of ARC scores."""
    def evaluate(folder, protocol, rows, task, model_factory, tok, args):
        if task != "arc_challenge":
            return evaluate_one(folder, protocol, rows, task, model_factory, tok, args)

        settings = dict(protocol["settings"])
        sources = dict(settings["eval_code_sha256"])
        for filename in ("arc_multi.py", "eval_downstream_batched.py"):
            sources[filename] = hashlib.sha256((HERE / filename).read_bytes()).hexdigest()
        settings.update(eval_code_sha256=sources, question_batch_size=question_batch_size,
                        choice_batch_size=args.arc_choice_batch_size)
        protocol = dict(protocol, settings=settings)
        index_by_id = {row["id"]: i for i, row in enumerate(rows)}
        cached_start = None
        cached_results = []

        def predict_one(task_name, model, tokenizer, one_row, options):
            nonlocal cached_start, cached_results
            row, = one_row
            index = index_by_id[row["id"]]
            start = index - index % question_batch_size
            if start != cached_start:
                group = rows[start:start + question_batch_size]
                group_scores = list(score_questions(model, tokenizer, group, device="cuda:0",
                                                    choice_batch_size=options.arc_choice_batch_size))
                if (len(group_scores) != len(group) or
                        any(score["id"] != item["id"] or type(score.get("correct")) is not bool
                            or type(score.get("correct_norm")) is not bool
                            for score, item in zip(group_scores, group))):
                    raise ValueError("ARC 批量评分输出与题目不匹配")
                cached_start, cached_results = start, group_scores
            return [cached_results[index - start]]

        # The original CLI owns one evaluation on one GPU per process.
        # Its ARC loop requests one row at a time, including on a partial-group restart.
        original_predict = base.predict
        try:
            base.predict = predict_one
            return evaluate_one(folder, protocol, rows, task, model_factory, tok, args)
        finally:
            base.predict = original_predict

    return evaluate


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--arc-question-batch-size", type=int, default=1,
                        help="ARC 一组的题数；多个题的选项按 --arc-choice-batch-size 分批前向")
    options, rest = parser.parse_known_args()
    if options.arc_question_batch_size < 1:
        parser.error("--arc-question-batch-size 必须大于零")
    if "-h" in rest or "--help" in rest:
        print(parser.format_help(), end="")

    original_argv = sys.argv
    original_evaluate = base.evaluate_task
    try:
        sys.argv = [original_argv[0], *rest]
        if options.arc_question_batch_size > 1:
            from arc_multi import score_questions
            base.evaluate_task = batched_evaluator(original_evaluate, options.arc_question_batch_size,
                                                   score_questions)
        base.main()
    finally:
        sys.argv = original_argv
        base.evaluate_task = original_evaluate


if __name__ == "__main__":
    main()

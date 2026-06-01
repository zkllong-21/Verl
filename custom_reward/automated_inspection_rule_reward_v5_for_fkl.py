import re

import numpy as np

import os
import time
import torch.distributed as dist

def debug_print(*args, **kwargs):
    log_dir = "/gpu-nas/experiment_workspace/wangjingye/verl/log/verl_distill_ai/qwen3_4b_from_qwen3_32b_vllm_FSDP_260522_GKD_FKL"
    os.makedirs(log_dir, exist_ok=True)
    
    pid = os.getpid()
    rank = dist.get_rank() if dist.is_initialized() else "none"
    # 改为完整的日期时间格式
    current_time = time.strftime("%Y-%m-%d %H:%M:%S")
    
    log_file = os.path.join(log_dir, f"worker_pid{pid}_rank{rank}.log")
    
    with open(log_file, "a") as f:
        print(f"[{current_time}][Rank {rank}]", *args, **kwargs, file=f, flush=True)


def process_response(solution_str):
    match = re.search(r'</think>(.*)', solution_str, re.DOTALL)
    if match:
        # 提取匹配的文本
        result = match.group(1)
        return result.strip("\n")
    else:
        return solution_str


def parse_faithfullness_res(response):
    content = process_response(response)
    logger.info(f"faithfulness纯输出结果：{content}")

    if "<no_factual_statement/>" in content:
        return -2, "<no_factual_statement/>"

    stage1, stage2 = content.split("\n\n---\n\n")

    pattern1 = r'<statement>(.*?)</statement>'

    statements1 = re.findall(pattern1, stage1, flags=re.DOTALL)
    if statements1:
        facts1 = [s.strip() for s in statements1]
    else:
        return None

    logger.info(f"faithfulness的facts1结果：{facts1}")

    statements2 = stage2.split("针对<statement>")
    pattern_statement = r"(.*?)</statement>"
    pattern_analyse = r"</statement>：\n分析：(.*?)\n评分："
    pattern_score = r'评分：\[\[(Fully supported|Partially supported|No support)\]\]'

    facts_detail = {}

    all_score = 0
    for statement_text in statements2:
        if "第二阶段结果" in statement_text:
            continue
        logger.info(f"faithfulness的statement结果：{statement_text}")
        statement = re.findall(pattern_statement, statement_text, flags=re.DOTALL)
        logger.info(f"faithfulness的statement解析结果：{statement}")
        assert len(statement) == 1

        analyse = re.findall(pattern_analyse, statement_text, flags=re.DOTALL)
        logger.info(f"faithfulness的analyse结果：{analyse}")
        assert len(analyse) == 1

        score = re.findall(pattern_score, statement_text, flags=re.DOTALL)
        logger.info(f"faithfulness的score结果：{score}")
        assert len(score) == 1

        logger.info(f"faithfulness的score和analyse的解析结果：{score[-1]}，{analyse[-1]}")

        facts_detail[statement[-1]] = {"analyse": analyse[-1], "score": score[-1]}
        logger.info(f"faithfulness的详细结果：{facts_detail}")

        if score[-1] == "Fully supported":
            all_score += 10
        elif score[-1] == "Partially supported":
            all_score += 5
        elif score[-1] == "No support":
            all_score += 0
        else:
            assert False, logger.info(
                f"Error: The format of the faithfulness results ({statement_text}) is not standardized.")

        logger.info(f"faithfulness的当前总分结果：{all_score}")

    average_score = all_score / len(facts_detail)

    # 验证陈述的一致性
    assert len(facts_detail) == len(facts1), logger.info(
        f"Error: The number of statements in stage 1 and 2 is inconsistent.")
    for fact in facts1:
        assert fact in facts_detail.keys(), logger.info(f"Error: stage1 fact ({fact}) not find in stage2.")

    return average_score, facts_detail


def soft_rule_reward(score, ground_truth):

    # 分段区间
    segs = [(0.0, 4.0), (4.0, 7.0), (7.0, 10.1)]

    weight = -100
    for seg in segs:
        if seg[0] <= ground_truth < seg[1]:
            if seg[0] <= score < seg[1]:
                weight = 1
            else:
                weight = 0
            break

    d = abs(score - ground_truth)

    if weight == 1:
        reward = weight * np.exp(-d ** 2 / (2 * 1.8 ** 2))
    elif weight == 0:
        # reward = weight * (1 - np.exp(-d ** 2 / (2 * 2.5 ** 2)))
        reward = 0.0
    else:
        reward = 0.0

    acc = True if weight == 1.0 else False
    return reward, acc


def hlup_compute_score(solution_str, ground_truth):
    ground_truth = float(ground_truth)
    numbers = re.findall(r'\[\[(\d+\.\d+|\d+)\]\]', solution_str, re.DOTALL)

    acc = False
    if numbers and len(numbers) == 1:
        score = float(numbers[-1])

        if score < 0 or score > 10:
            reward = 0
        else:
            reward, acc = soft_rule_reward(score, ground_truth)
    else:
        reward = 0

    return {
        "score": reward,
        "acc": acc
    }


def ai_compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    sandbox_fusion_url=None,
    concurrent_semaphore=None,
    memory_limit_mb=None,
):
    """Compute the score for a given solution based on the data source.

    Args: DAPO reward manager will pass the following parameters
        data_source (str): The source dataset identifier which determines the scoring method.
        solution_str (str): The solution string to be evaluated.
        ground_truth (str): The ground truth answer for comparison.
        extra_info (dict, optional): Additional information that might be needed for scoring. Defaults to None.

    Returns:
        float: The computed score as a floating point number. If the result is a dictionary,
               it returns the dictionary instead.

    Raises:
        NotImplementedError: If the reward function is not implemented for the given data source.
    """

    solution_str_process = process_response(solution_str)

    if data_source in [
        "helpfulness_dapo",
        "logicality_dapo",
        "upstream_dapo"
    ]:
        res = hlup_compute_score(solution_str_process, ground_truth)

    # elif data_source == "faithfulness":

    else:
        raise NotImplementedError(f"Reward function is not implemented for {data_source=}")

    debug_print(f"dedup_key为【{extra_info['dedup_key']}】的评分情况为：{res}\n\n输出response为{solution_str}")

    if isinstance(res, dict):
        return res
    elif isinstance(res, int | float | bool):
        return float(res)
    else:
        return float(res[0])


# ---------------- 测试 ----------------
if __name__ == "__main__":
    for anchor in range(11):

        test_scores = ["[[0]]", "[[1]]", "[[2]]", "[[3]]", "[[4]]", "[[5]]", "[[6]]", "[[7]]", "[[8]]", "[[9]]", "[[10]]"]
        print(f" =========anchor = {anchor}===========")
        for s in test_scores:
            print(f" score={s}, reward={ai_compute_score('upstream_dapo', s, anchor)}")
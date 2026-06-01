import json
import re

import numpy as np


def process_response(text):
    match = re.search(r'</think>(.*)', text, re.DOTALL)
    if match:
        # 提取匹配的文本
        result = match.group(1)
        return result
    else:
        return text


def calculate_exact_accuracy(predicted: set[str], actual: set[str]) -> bool:
    """
    计算完全匹配的正确率
    """
    return predicted == actual


def calculate_containment_accuracy(predicted: set[str], actual: set[str]) -> bool:
    """
    计算包含关系的正确率：
    - 如果实际标注为空，预测结果也应该为空才算对
    - 如果实际标注不为空，预测结果包含实际标注就算对
    """
    if len(actual) == 0:
        return len(predicted) == 0
    else:
        return actual.issubset(predicted)


def calculate_other_containment_accuracy(predicted: set[str], actual: set[str]) -> bool:
    """
    计算包含关系的正确率：
    - 如果实际标注为空，预测结果也应该为空才算对
    - 如果实际标注不为空，预测结果包含实际标注就算对
    """
    if len(predicted) == 0:
        return len(actual) == 0
    else:
        return predicted.issubset(actual)


def calculate_intersection_accuracy(predicted: set[str], actual: set[str]) -> bool:
    """
    计算包含关系的正确率：
    - 如果实际标注为空，预测结果也应该为空才算对
    - 如果实际标注不为空，预测结果包含实际标注就算对
    """
    if len(predicted) == 0:
        return len(actual) == 0
    else:
        return not predicted.issubset(actual) and not actual.issubset(predicted) and len(actual & predicted) > 0


def nl_compute_score(response_list: set[str], ground_truth: set[str], extra_info: dict) -> dict:

    # 完全匹配情况
    score_match = 1 if calculate_exact_accuracy(response_list, ground_truth) else 0

    # 召回情况
    score_recall = 1 if calculate_containment_accuracy(response_list, ground_truth) else 0

    # 精确率情况
    score_precision = 1 if calculate_other_containment_accuracy(response_list, ground_truth) else 0

    # 交叉情况
    score_intersection = 1 if calculate_intersection_accuracy(response_list, ground_truth) else 0

    weight = 1 if extra_info is None else extra_info.get("weight", 1)
    reward = weight * (0.5 * score_match + 0.3 * score_precision + 0.2 * score_recall + 0.1 * score_intersection)
    acc = False if score_match == 0 else True

    return {
        "score": reward,
        "precision": score_precision,
        "recall": score_recall,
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

    pattern_json = r"```json\n(.*?)\n```"
    format_score = 0.0

    try:
        answer_str = process_response(solution_str)
        response = json.loads(re.findall(pattern_json, answer_str, re.DOTALL)[0])

        response_list = []
        for label in response:
            response_list.append(label["一级标签"])

        assert len(response_list) < 3 and len(response_list) == len(set(response_list))

        if "【分析】" in answer_str and "【最终结果】" in answer_str:
            format_score = 0.05

    except:
        return {
        "score": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "acc": False
    }

    ground_truth = json.loads(ground_truth)

    res = nl_compute_score(set(response_list), set(ground_truth), extra_info)
    res["score"] += format_score

    if isinstance(res, dict):
        return res
    elif isinstance(res, int | float | bool):
        return float(res)
    else:
        return float(res[0])


# ---------------- 测试 ----------------
if __name__ == "__main__":
    extra_info = {'dedup_key': 'train_set_0807_d6Q06NQldljlUAEuljb5_6894aa1300f6c12763891ed8', 'weight': 10.0}

    # extra_info = {"dedup_key": "sdjishdvihvs"}
    input = "<think>\n\n</think>\n\n【分析】xxxxx\n\n【最终结果】\n```json\n[\n    {\n        \"一级标签\": \"标签1\"\n    }\n ]\n```"
    # input = "<think>\n\n</think>\n\n【分析】xxxxx\n\n【最终结果】\n```json\n[]\n```"
    gt = "[\n            \"标签1\"\n, \"标签2\"\n        ]"
    # gt = "[\n              ]"
    print(f"reward={ai_compute_score('upstream_dapo', input, gt, extra_info)}")
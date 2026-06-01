import json
import re

import numpy as np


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


def nl_compute_score(response_list: set[str], ground_truth: set[str], extra_info: dict) -> dict:

    # 完全匹配情况
    score_match = 1 if calculate_exact_accuracy(response_list, ground_truth) else 0

    # 召回情况
    score_recall = 1 if calculate_containment_accuracy(response_list, ground_truth) else 0

    # 精确率情况
    score_precision = 1 if calculate_other_containment_accuracy(response_list, ground_truth) else 0

    weight = 1 if extra_info is None else extra_info.get("weight", 1)
    if weight == 10:
        weight_match, weight_precision, weight_recall = 10, 10, 10
    elif weight == 5:
        weight_match, weight_precision, weight_recall = 5, 1, 5
    elif weight == 1:
        weight_match, weight_precision, weight_recall = 1, 1, 1
    else:
        weight_match, weight_precision, weight_recall = 1, 1, 1

    reward = 0.5 * score_match * weight_match + 0.3 * score_precision * weight_precision + 0.2 * score_recall * weight_recall
    acc = False if score_match == 0 else True
    # print(reward, weight, weight_match, weight_precision, weight_recall)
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

    try:
        response = json.loads(solution_str.replace("<think>\n\n</think>\n\n```json\n", "").replace("\n```", ""))

        response_list = []
        for label in response:
            response_list.append(label["一级标签"])

        assert len(response_list) < 3 and len(response_list) == len(set(response_list))

    except:
        return {
        "score": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "acc": False
    }

    ground_truth = json.loads(ground_truth)

    res = nl_compute_score(set(response_list), set(ground_truth), extra_info)

    if isinstance(res, dict):
        return res
    elif isinstance(res, int | float | bool):
        return float(res)
    else:
        return float(res[0])


# ---------------- 测试 ----------------
if __name__ == "__main__":

    input = "<think>\n\n</think>\n\n```json\n[\n    {\n        \"判断依据\": \"资讯标题及正文提到‘新一份《施政报告》正式发表’，其中‘多次强调人工智能(AI)的战略地位’，并‘设立‘AI效能提升组’’，‘规划于2026年成立‘香港人工智能研发院’’，属于政府对人工智能产业的政策规划与支持措施，符合‘行业/产业政策’中‘行业规划发布’这一二级标签，因此匹配一级标签‘行业/产业政策’。\",\n        \"一级标签\": \"行业/产业政策\"\n    },\n    {\n        \"判断依据\": \"资讯正文提及‘中国信通院携手北京航空航天大学、中国软件行业协会及百度智能云，成立中国人工智能产业发展联盟(AIIA)软件智能化委员会’，属于产业界为推动AI发展而成立的专业组织，反映短期内AI产业内的创新动态与合作热点，符合‘行业/产业热点’中‘科技创新突破’和‘数字化转型’等二级标签，因此匹配一级标签‘行业/产业热点’。\",\n        \"一级标签\": \"行业/产业热点\"\n    }\n]\n```"
    gt = "[\n            \"行业/产业政策\"\n        ]"
    print(f"reward={ai_compute_score('upstream_dapo', input, gt, {'dedup_key': 'train_set_0806_KXvHzex6UscthvGhv8Ak_6893c5ae00f6c1276388f4c8', 'weight': 5})}")
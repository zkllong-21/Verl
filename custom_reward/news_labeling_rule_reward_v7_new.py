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


def calculate_precision_accuracy(predicted: set[str], actual: set[str]) -> bool:
    """
    计算包含关系的正确率：
    - 如果实际标注为空，预测结果也应该为空才算对
    - 如果实际标注不为空，预测结果包含实际标注就算对
    """
    return predicted.issubset(actual)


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


def calculate_intersection_accuracy(predicted: set[str], actual: set[str], weight: float) -> float:
    """
    计算包含关系的正确率：
    - 如果实际标注为空，预测结果也应该为空才算对
    - 如果实际标注不为空，预测结果包含实际标注就算对
    """
    if len(actual) == 0 or len(predicted) == 0:
        if len(predicted) == len(actual):
            recall = 1
            precision = 1
        else:
            recall = 0
            precision = 0
    else:
        recall = len(actual.intersection(predicted)) / len(actual)
        precision = len(actual.intersection(predicted)) / len(predicted)
    
    if recall == 0 and precision == 0:
        return 0
    else:
        return (1 + weight**2) * (precision * recall) / ((weight**2 * precision) + recall)



def nl_compute_score(response_list: set[str], ground_truth: set[str], weight: bool) -> dict:

    # 完全匹配情况
    score_match = 1 if calculate_exact_accuracy(response_list, ground_truth) else 0

    # 召回情况
    score_recall = 1 if calculate_containment_accuracy(response_list, ground_truth) else 0

    # 精确率情况
    score_precision = 1 if calculate_other_containment_accuracy(response_list, ground_truth) else 0

    # 精确率情况-空
    score_precision_empty = 1 if calculate_precision_accuracy(response_list, ground_truth) else 0

    # 精确率情况-重要
    score_precision_important = score_precision * 3.90 if weight else 0

    # 召回率情况
    # score_f1_float = calculate_intersection_accuracy(response_list, ground_truth, weight)

    reward = 0.0 * score_match + 1.0 * score_precision

    acc = False if score_match == 0 else True

    return {
        "score": reward,
        "precision": score_precision,
        "precision_empty": score_precision_empty,
        "precision_important": score_precision_important,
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
        "acc": False,
        "precision": 0.0,
        "precision_empty": 0.0,
        "precision_important": 0.0,
        "recall": 0.0
    }

    ground_truth = json.loads(ground_truth)

    res = nl_compute_score(set(response_list), set(ground_truth), weight=extra_info["important"])

    if isinstance(res, dict):
        return res
    elif isinstance(res, int | float | bool):
        return float(res)
    else:
        return float(res[0])


# ---------------- 测试 ----------------
if __name__ == "__main__":

    # input = "<think>\n\n</think>\n\n```json\n[\n    {\n        \"判断依据\": \"资讯标题及正文提到‘新一份《施政报告》正式发表’，其中‘多次强调人工智能(AI)的战略地位’，并‘设立‘AI效能提升组’’，‘规划于2026年成立‘香港人工智能研发院’’，属于政府对人工智能产业的政策规划与支持措施，符合‘行业/产业政策’中‘行业规划发布’这一二级标签，因此匹配一级标签‘行业/产业政策’。\",\n        \"一级标签\": \"行业/产业政策\"\n    },\n    {\n        \"判断依据\": \"资讯正文提及‘中国信通院携手北京航空航天大学、中国软件行业协会及百度智能云，成立中国人工智能产业发展联盟(AIIA)软件智能化委员会’，属于产业界为推动AI发展而成立的专业组织，反映短期内AI产业内的创新动态与合作热点，符合‘行业/产业热点’中‘科技创新突破’和‘数字化转型’等二级标签，因此匹配一级标签‘行业/产业热点’。\",\n        \"一级标签\": \"行业/产业热点\"\n    }\n]\n```"
    input = "<think>\n\n</think>\n\n```json\n[]"
    gt = "[\n            \"行业/产业政策1\"\n, \"行业/产业热点2\"\n        ]"
    # gt = "[]"
    print(f"reward={ai_compute_score('upstream_dapo', input, gt)}")

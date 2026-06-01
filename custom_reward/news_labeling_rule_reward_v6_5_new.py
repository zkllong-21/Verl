import json
import re

import numpy as np

tier_labels = ['宏观经济数据', '国内政策', '海外政策', '宏观热点', '行业/产业政策', '行业/产业趋势', '企业经营', '经营风险', '担保风险', '环保风险', '企业管理', '管理风险', '企业财务', '财务风险', '对外投资', '海外投资', '投资风险', '债券融资筹备', '债券发行', '违约风险', '新股发行', '再融资', '融资风险', '股东行为', '欺诈失信', '监管处罚', '主体评级', '债项评级', '机构行为', '股票交易', '债券履约', '基金交易', '基金经理变动']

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


def calculate_important_accuracy(predicted: set[str], actual: set[str]):
    """
    计算包含关系的正确率：
    - 如果实际标注为空，预测结果也应该为空才算对
    - 如果实际标注不为空，预测结果包含实际标注就算对
    """
    important_model_list = []
    for label_model in predicted:
        if label_model in tier_labels:
            important_model_list.append(label_model)
    
    important_gt_list = []
    for label_gt in actual:
        if label_gt in tier_labels:
            important_gt_list.append(label_gt)

    score_important = 1
    weight_important = 1
    if len(important_gt_list) == 0 and len(important_model_list) != 0:
        score_important = 0
    elif len(important_gt_list) != 0 and len(important_model_list) == 0:
        score_important = 1
    elif len(important_gt_list) == 0 and len(important_model_list) == 0:
        score_important = 1
        weight_important = 1.0
    else:
        for important_model in important_model_list:
            if important_model not in important_gt_list:
                score_important = 0
                break
        if score_important != 0:
            weight_important = 1.0

    return score_important, weight_important


def nl_compute_score(response_list: set[str], ground_truth: set[str], weight: float) -> dict:

    # 完全匹配情况
    score_match = 1 if calculate_exact_accuracy(response_list, ground_truth) else 0

    # 召回情况
    score_recall = 1 if calculate_containment_accuracy(response_list, ground_truth) else 0

    # 精确率情况
    score_precision = 1 if calculate_other_containment_accuracy(response_list, ground_truth) else 0

    # 精确率情况-空
    score_precision_empty = 1 if calculate_precision_accuracy(response_list, ground_truth) else 0


    if len(response_list) == 0 and len(ground_truth) != 0:
        score_empty = 0
    elif len(response_list) != 0 and len(ground_truth) == 0:
        score_empty = 0
    elif len(response_list) == 0 and len(ground_truth) == 0:
        score_empty = 1
    elif len(response_list) != 0 and len(ground_truth) != 0:
        score_empty = 1
    else:
        assert False


    # 重要标签的准确率情况
    score_important, weight_important = calculate_important_accuracy(response_list, ground_truth)

    # 重要标签的惩罚
    score_important_critic = -1 if score_important == 0 else 0
    score_empty_critic = -0.5 if score_empty == 0 else 0

    reward = weight_important * score_precision + score_important_critic + score_empty_critic

    acc = False if score_match == 0 else True

    return {
        "score": reward,
        "precision": score_precision,
        "precision_empty": score_precision_empty,
        "precision_empty_score": score_empty,
        "precision_important": score_important,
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
        "precision_empty_score": 0.0,
        "precision_important": 0.0,
        "recall": 0.0
    }

    ground_truth = json.loads(ground_truth)

    res = nl_compute_score(set(response_list), set(ground_truth), weight=None)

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

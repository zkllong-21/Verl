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



def nl_compute_score(response_set: set[str], ground_truth_set: set[str], weight: float) -> dict:

    # print(response_set)
    # print(ground_truth_set)
    # 完全匹配情况
    score_match = 1 if calculate_exact_accuracy(response_set, ground_truth_set) else 0

    # 召回情况
    score_recall = 1 if calculate_containment_accuracy(response_set, ground_truth_set) else 0

    # 精确率情况
    score_precision = 1 if calculate_other_containment_accuracy(response_set, ground_truth_set) else 0

    # 精确率情况-空
    score_precision_empty = 1 if calculate_precision_accuracy(response_set, ground_truth_set) else 0

    # 召回率情况
    # score_f1_float = calculate_intersection_accuracy(response_list, ground_truth, weight)

    reward = 0.0 * score_match + 1.0 * score_precision

    acc = False if score_match == 0 else True

    return {
        "score": reward,
        "precision": score_precision,
        "precision_empty": score_precision_empty,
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
            # 字段和其输出的类型的校验
            assert "二级标签" in label.keys() and "行为体" in label.keys() and "行业" in label.keys() and "改写标题" in label.keys() and \
                    "摘要" in label.keys() and "判断依据" in label.keys() and "置信度" in label.keys()
            assert isinstance(label["二级标签"], str) and isinstance(label["行为体"], str) and isinstance(label["行业"], str) and \
                    isinstance(label["改写标题"], str) and isinstance(label["摘要"], str) and isinstance(label["判断依据"], str) and \
                    isinstance(label["置信度"], (float, int)) and not isinstance(label["置信度"], bool)
                    
            # 转换成元组
            dict_temp = (
                ("二级标签", label["二级标签"]),
                ("行为体", label["行为体"]),
                ("行业", label["行业"]),
            )
            response_list.append(dict_temp)
        response_set = set(response_list)

    except:
        return {
        "score": 0.0,
        "acc": False,
        "precision": 0.0,
        "precision_empty": 0.0,
        "recall": 0.0
    }

    ground_truth = json.loads(ground_truth)
    ground_truth_list = []
    for label in ground_truth:
        dict_temp = (
                ("二级标签", label["二级标签"]),
                ("行为体", label["行为体"]),
                ("行业", label["行业"]),
            )
        ground_truth_list.append(dict_temp)
    ground_truth_set = set(ground_truth_list)

    res = nl_compute_score(response_set, ground_truth_set, weight=1)

    if isinstance(res, dict):
        return res
    elif isinstance(res, int | float | bool):
        return float(res)
    else:
        return float(res[0])


# ---------------- 测试 ----------------
if __name__ == "__main__":
    input = "<think>\n\n</think>\n\n```json\n[\n    {\n        \"二级标签\": \"业绩亏损\",\n        \"行为体\": \"海南高速\",\n        \"行业\": \"\",\n        \"改写标题\": \"海南高速2025年中期归母净利润亏损3531万元\",\n        \"摘要\": \"海南高速2025年中期报告显示，公司实现营业收入1.71亿元，但归母净利润亏损3531万元，业绩呈现亏损状态。\",\n        \"判断依据\": \"资讯正文明确提及海南高速2025年中期归母净利润为-3531万元，符合'业绩亏损'标签定义中'企业报告期内业绩呈现亏损状态'的核心特征。该数据属于客观财务事实，无主观推测成分。\",\n        \"置信度\": false\n    }\n]\n```"
    # input = "<think>\n\n</think>\n\n```json\n[]\n```"
    
    gt = "[\n            {\n                \"二级标签\": \"数字化转型\",\n                \"行为体\": \"\",\n                \"行业\": \"社会服务\",\n                \"改写标题\": \"\",\n                \"摘要\": \"微信支付在港餐饮业覆盖率超70%，今年暑期交易笔数同比增长35%，助力本地餐厅提升运营效率，推动餐饮消费复苏。\",\n                \"判断依据\": \"资讯提到微信支付的数字化能力帮助香港本地餐厅提升经营效率，符合企业应用数字技术重构业务流程的定义。\",\n                \"置信度\": 0.0\n            },\n            {\n                \"二级标签\": \"业绩亏损\",\n                \"行为体\": \"海南高速\",\n                \"行业\": \"\",\n                \"改写标题\": \"\",\n                \"摘要\": \"受《一饭封神》节目带动及暑期旅游热潮影响，7-8月香港餐饮业微信支付交易笔数同比增长35%，消费显著回暖。\",\n                \"判断依据\": \"资讯指出今年7-8月香港餐饮消费因内地游客赴港‘打卡’而显著增长，属于暑假期间消费数据明显高于日常水平的情形。\",\n                \"置信度\": \"0.0\"\n            }\n        ]"
    # gt = "[]"
    print(f"reward={ai_compute_score('upstream_dapo', input, gt)}")

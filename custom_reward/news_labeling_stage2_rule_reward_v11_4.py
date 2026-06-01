import json
import re

import numpy as np


tier1_tuple=('财政政策收紧', '货币政策收紧', '贸易政策收紧', '财政政策收紧', '货币政策收紧', '贸易政策收紧', '海外禁令发布', '美债危机升级', '中东局势动荡', '行业调控', '企业倒闭', '子公司/分支机构/工厂倒闭', '发生项目问题', '发生重大损失', '破产清算', '破产重整', '债务重组', '资产剥离', '资金周转困难', '发生产品问题', '工厂停产', '发生安全事故', '重要客户流失', '关联方利益输送', '资产查封/扣押/冻结', '市场份额下降', '议价能力下降', '出现担保代偿风险', '违规担保', '法人异常', '实际控制人异常', '董监高异常', '不良贷款率提升', '被出具非标审计意见', '财务造假', '偷税/漏税', '资金挪用/占用', '对赌失败/出现商誉减值风险', '触发地产三条红线', '金融机构监管指标预警', '企业投资决策失误', '企业投资方案终止', '企业重组失败', '债券项目注册终止', '出现债券兑付风险', '未按时兑付本金', '未按时兑付利息', '未按时兑付本息', '触发事先约束条款', '触发交叉违约', '技术性违约', '担保违约', '商票逾期', 'IPO终止', '融资进度推迟', '融资成本上升', '借款过多', '授信减少', '追加抵押/担保', '续贷间断', '控制权削弱', '融资监管收紧', '内幕交易/操纵证券市场', '欺诈造假', '承诺失信', '纳入失信被执行人名单', '证监会/局行政处罚', '外汇管理局行政处罚', '央行行政处罚', '金融监管总局行政处罚', '立案调查', '反垄断审查', '主体评级展望负面', '债券评级展望负面', '被出具沽空报告', '实施风险警示', '撤销风险警示', '股票退市/进入退市整理期', '债券票面利率调整异动')
tier2_tuple=('GDP增速目标公布', 'GDP低于预期', 'CPI涨幅目标公布', 'PMI低于预期', '工业增速目标公布', '固定资产投资降速', '社会消费品零售总额低于预期', '进出口总额低于预期', '社融数据低于预期', 'LPR调整', '人民币行情异动', '出生率下降', '海外重要经济数据发布', '财政政策宽松', '货币政策宽松', '贸易政策宽松', '财政政策宽松', '货币政策宽松', '贸易政策宽松', '消费刺激', '政府化债', '中概股回流', '人民币国际化', '海外禁令取消/终止', '美国关税政策变动', '美联储降息', '行业刺激', '行业触底反弹', '行业衰退', '企业战略公布', '经营数据发布', '经营展望发布', '主营业务变更', '新设子公司/新设分支机构/新建工厂', '工厂复工', '重大采购', '发生重大交易', '市场份额上升', '议价能力提升', '丧失特许经营权', '资产抵押', '拖欠款项', '出现资金回收风险', '产品/技术研发终止', '产能过剩', '产能不足', '重大设备故障', '产品减产/停产', '物流渠道中断', '库存积压/短缺', '订单减少', '终止交易/合作', '澄清辟谣/危机公关事件', '诉讼进展变动', '新增诉讼', '数据泄露', '外部经营环境变差', '其他经营风险', '担保过多', '其他担保风险', '环境污染', '环保/碳排放不达标', '环评手续不完备', '其他环保风险', '实控人变更', '第一大股东变更', '管理层内部矛盾', '内部治理制度不完善', '裁员/降薪', '其他管理风险', '收入大幅上升', '利润大幅上升', '扭亏为盈', '业绩预减', '业绩低于预期', '业绩亏损', '盈利能力下降', '成长能力下降', '营运能力下降', '偿债能力下降', '负债率过高', '应收账款周转率过低', '应收账款大幅增加', '存货周转率过低', '现金流转差', '研发投入资本化过高', '财务差错', '财报延期披露', '变更会计师/会计师事务所', '其他财务风险', '收购兼并', '跨境并购', '其他投资风险', '获准注册额度', '债券推迟/取消发行', '存量逾期债务处理', '未按时兑付回售款', '未按时兑付回售款和利息', '债券展期', '交叉违约引起提前到期', '利息递延', '提前到期未兑付', '违约处置进展公布', '违约债持有人会议举办', '违约债付息兑付预告', '其他违约风险', 'IPO筹备/辅导备案', 'IPO提交招股书', '发布定增预案', '发布公开增发预案', '其他融资风险', '股票解禁', '股权冻结', '失信行为进展公布', '移出失信被执行人名单', '其他欺诈失信', '证监会/局行政监管', '证监会/局其他处罚', '交易所自律监管', '交易所纪律处分', '交易所其他处罚', '协会自律管理', '协会自律处分', '协会移交监管', '央行纪律处分', '金融监管总局纪律处分', '其他监管处罚', '主体评级调低', '主体评级展望调低', '债券评级调低', '债券评级展望调低', '股票估值下调', '债券估值下调', '股票跌停', '股票创新低', '纳入重要指数', '从重要指数成分中剔除', '基金巨额赎回', '基金经理变动')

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

    if len(predicted) == 0:
        return len(actual) == 0
    else:
        return predicted.issubset(actual)


def calculate_other_containment_accuracy(predicted: set, actual: set) -> float:
    """
    计算包含关系的正确率：
    - 如果实际标注为空，预测结果也应该为空才算对
    - 如果实际标注不为空，预测结果包含实际标注就算对
    """
    important_list = []
    for label in actual:
        assert label[0][0] == "二级标签"
        if label[0][1] in tier1_tuple or label[0][1] in tier2_tuple:
            important_list.append(label)

    # # 先进行“组精确率”的匹配操作
    # for key in predicted.keys():
    #     if key not in actual.keys() or set(predicted[key]) == set(actual[key]):
    #             score += 0.2
    #             break


    if len(important_list) == 0: # 没有重要标签时正常处理
        return 1
    else: # 存在重要标签需要特殊处理
        important_set = set(important_list)

        # print(important_set)
        # print(predicted)

        if predicted.issubset(important_set):
            return 1
        else:
            return 0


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
    weight_1, weight_2 = 0, 0
    important_1_model_list = []
    important_2_model_list = []
    for label_model in predicted:
        if label_model[0] in tier1_tuple:
            important_1_model_list.append(label_model)
        
        if label_model[0] in tier2_tuple:
            important_2_model_list.append(label_model)
    
    important_1_gt_list = []
    important_2_gt_list = []
    for label_gt in actual:
        if label_gt[0] in tier1_tuple:
            important_1_gt_list.append(label_gt)
        
        if label_gt[0] in tier2_tuple:
            important_2_gt_list.append(label_gt)

    score_important_1 = 1
    if len(important_1_gt_list) == 0 and len(important_1_model_list) != 0:
        score_important_1 = 0
    elif len(important_1_gt_list) != 0 and len(important_1_model_list) == 0:
        score_important_1 = 1
    elif len(important_1_gt_list) == 0 and len(important_1_model_list) == 0:
        score_important_1 = 1
        weight_1 = 1.5
    else:
        for important_1_model in important_1_model_list:
            if important_1_model not in important_1_gt_list:
                score_important_1 = 0
                break
        if score_important_1 != 0:
            weight_1 = 3

    score_important_2 = 1
    if len(important_2_gt_list) == 0 and len(important_2_model_list) != 0:
        score_important_2 = 0
    elif len(important_2_gt_list) != 0 and len(important_2_model_list) == 0:
        score_important_2 = 1
    elif len(important_2_gt_list) == 0 and len(important_2_model_list) == 0:
        score_important_2 = 1
        weight_2 = 2
    else:
        for important_2_model in important_2_model_list:
            if important_2_model not in important_2_gt_list:
                score_important_2 = 0
                break
        if score_important_2 != 0:
            weight_2 = 5

    if weight_1 == 0 and weight_2 != 0:
        weight = weight_2
    elif weight_1 != 0 and weight_2 == 0:
        weight = weight_1
    elif weight_1 == 0 and weight_2 == 0:
        weight = 1
    elif weight_1 != 0 and weight_2 != 0:
        weight = (weight_1 + weight_2) / 2

    return score_important_1, score_important_2, weight


def nl_compute_score(response_set: set, ground_truth_set: set, weight: float) -> dict:

    print(ground_truth_set)
    print(response_set)

    # 完全匹配情况
    score_match = 1 if calculate_exact_accuracy(response_set, ground_truth_set) else 0

    # 召回情况
    score_recall = 1 if calculate_containment_accuracy(response_set, ground_truth_set) else 0

    # 精确率情况
    score_precision = 1 if calculate_precision_accuracy(response_set, ground_truth_set) else 0
    
    # 重要标签的准确率情况
    score_important_1, score_important_2, weight_important = calculate_important_accuracy(response_set, ground_truth_set)

    # 重要标签的惩罚
    score_critic1 = -5 if score_important_1 == 0 else 0
    score_critic2 = -10 if score_important_2 == 0 else 0

    reward = weight_important * score_precision + score_critic1 + score_critic2

    acc = False if score_match == 0 else True

    return {
        "score": reward,
        "precision_important_1": score_important_1,
        "precision_important_2": score_important_2,
        "precision": score_precision,
        "recall": score_recall,
        "acc": acc
    }

        
def should_focus_on_industry(tag_group: str, primary_label: str) -> bool:
    if tag_group in ["宏观", "行业/产业"]:
        return True
    if tag_group == "金融资产":
        if "市场统计" in primary_label or "热点" in primary_label:
            return True
    return False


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
            if should_focus_on_industry(extra_info["tag_group"], extra_info["primary_label"]):
                dict_temp = (
                label["二级标签"],
                label["行业"],
            )
            else:
                dict_temp = (
                label["二级标签"],
                label["行为体"]
                )
                
            response_list.append(dict_temp) 

    except:
        return {
        "score": 0.0,
        "precision_important_1": 0.0,
        "precision_important_2": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "acc": False
    }
    
    ground_truth = json.loads(ground_truth)
    ground_truth_list = []
    for label in ground_truth:
        # 转换成元组
        if should_focus_on_industry(extra_info["tag_group"], extra_info["primary_label"]):
            dict_temp = (
            label["二级标签"],
            label["行业"],
        )
        else:
            dict_temp = (
            label["二级标签"],
            label["行为体"]
            )
        ground_truth_list.append(dict_temp)

    res = nl_compute_score(set(response_list), set(ground_truth_list), weight=1)

    if isinstance(res, dict):
        return res
    elif isinstance(res, int | float | bool):
        return float(res)
    else:
        return float(res[0])


# ---------------- 测试 ----------------
if __name__ == "__main__":
    # input = "<think>\n\n</think>\n\n```json\n[\n    {\n        \"二级标签\": \"业绩亏损\",\n        \"行为体\": \"海南高速\",\n        \"行业\": \"\",\n        \"改写标题\": \"海南高速2025年中期归母净利润亏损3531万元\",\n        \"摘要\": \"海南高速2025年中期报告显示，公司实现营业收入1.71亿元，但归母净利润亏损3531万元，业绩呈现亏损状态。\",\n        \"判断依据\": \"资讯正文明确提及海南高速2025年中期归母净利润为-3531万元，符合'业绩亏损'标签定义中'企业报告期内业绩呈现亏损状态'的核心特征。该数据属于客观财务事实，无主观推测成分。\",\n        \"置信度\": 0.0\n    }\n]\n```"
    # input = "<think>\n\n</think>\n\n```json\n[\n    {\n        \"二级标签\": \"业绩亏损\",\n        \"行为体\": \"成都高速\",\n        \"行业\": \"\",\n        \"改写标题\": \"海南高速2025年中期归母净利润亏损3531万元\",\n        \"摘要\": \"海南高速2025年中期报告显示，公司实现营业收入1.71亿元，但归母净利润亏损3531万元，业绩呈现亏损状态。\",\n        \"判断依据\": \"资讯正文明确提及海南高速2025年中期归母净利润为-3531万元，符合'业绩亏损'标签定义中'企业报告期内业绩呈现亏损状态'的核心特征。该数据属于客观财务事实，无主观推测成分。\",\n        \"置信度\": 0.0\n    },\n    {\n        \"二级标签\": \"业绩亏损\",\n        \"行为体\": \"海南高速\",\n        \"行业\": \"\",\n        \"改写标题\": \"海南高速2025年中期归母净利润亏损3531万元\",\n        \"摘要\": \"海南高速2025年中期报告显示，公司实现营业收入1.71亿元，但归母净利润亏损3531万元，业绩呈现亏损状态。\",\n        \"判断依据\": \"资讯正文明确提及海南高速2025年中期归母净利润为-3531万元，符合'业绩亏损'标签定义中'企业报告期内业绩呈现亏损状态'的核心特征。该数据属于客观财务事实，无主观推测成分。\",\n        \"置信度\": 0.0\n    }\n]\n```"    # input = "<think>\n\n</think>\n\n```json\n[]\n```"
    # input = "[\n      {\n        \"一级标签\": \"财务风险\",\n        \"二级标签\": \"业绩亏损\",\n        \"行为体\": \"电气风电\",\n        \"行业\": \"电力设备\",\n        \"改写标题\": \"电气风电上半年营收增118.6%仍陷亏损，净利润-2.8亿元\",\n        \"摘要\": \"电气风电上半年营收同比增长118.6%至26.6亿元，但归母净利润亏损2.8亿元，成为五大风电整机上市公司中唯一亏损企业，凸显其经营压力。\",\n        \"判断依据\": \"资讯明确指出电气风电上半年归母净利润为-2.8亿元，符合'业绩亏损'定义中'企业报告期内业绩呈现亏损状态'的核心特征。\",\n        \"置信度\": 0.95\n      },\n      {\n        \"一级标签\": \"财务风险\",\n        \"二级标签\": \"存货周转率过低\",\n        \"行为体\": \"电气风电\",\n        \"行业\": \"电力设备\",\n        \"改写标题\": \"电气风电负债率攀升至新高，财务风险加剧\",\n        \"摘要\": \"电气风电负债率攀升至新高，叠加存货周转天数远超行业平均水平，显示其财务结构承压，偿债能力面临严峻考验。\",\n        \"判断依据\": \"资讯明确提及电气风电负债率升至新高，符合'负债率过高'定义中'企业负债总额占资产总额比例超出合理范围'的判定标准。\",\n        \"置信度\": 0.9\n      }\n    ]"
    
    input = "[{\n        \"一级标签\": \"财务风险\",\n        \"二级标签\": \"存货周转率过低\",\n        \"行为体\": \"电气风电\",\n        \"行业\": \"电力设备\",\n        \"改写标题\": \"电气风电负债率攀升至新高，财务风险加剧\",\n        \"摘要\": \"电气风电负债率攀升至新高，叠加存货周转天数远超行业平均水平，显示其财务结构承压，偿债能力面临严峻考验。\",\n        \"判断依据\": \"资讯明确提及电气风电负债率升至新高，符合'负债率过高'定义中'企业负债总额占资产总额比例超出合理范围'的判定标准。\",\n        \"置信度\": 0.9\n      }\n    ]"

    
    # gt = "[\n            {\n                \"二级标签\": \"数字化转型\",\n                \"行为体\": \"\",\n                \"行业\": \"社会服务\",\n                \"改写标题\": \"\",\n                \"摘要\": \"微信支付在港餐饮业覆盖率超70%，今年暑期交易笔数同比增长35%，助力本地餐厅提升运营效率，推动餐饮消费复苏。\",\n                \"判断依据\": \"资讯提到微信支付的数字化能力帮助香港本地餐厅提升经营效率，符合企业应用数字技术重构业务流程的定义。\",\n                \"置信度\": 0.0\n            },\n            {\n                \"二级标签\": \"业绩亏损\",\n                \"行为体\": \"海南高速\",\n                \"行业\": \"\",\n                \"改写标题\": \"\",\n                \"摘要\": \"受《一饭封神》节目带动及暑期旅游热潮影响，7-8月香港餐饮业微信支付交易笔数同比增长35%，消费显著回暖。\",\n                \"判断依据\": \"资讯指出今年7-8月香港餐饮消费因内地游客赴港‘打卡’而显著增长，属于暑假期间消费数据明显高于日常水平的情形。\",\n                \"置信度\": \"0.0\"\n            }\n        ]"
    # gt = "[\n            {\n                \"二级标签\": \"裁员/降薪\",\n                \"行为体\": \"\",\n                \"行业\": \"社会服务\",\n                \"改写标题\": \"\",\n                \"摘要\": \"微信支付在港餐饮业覆盖率超70%，今年暑期交易笔数同比增长35%，助力本地餐厅提升运营效率，推动餐饮消费复苏。\",\n                \"判断依据\": \"资讯提到微信支付的数字化能力帮助香港本地餐厅提升经营效率，符合企业应用数字技术重构业务流程的定义。\",\n                \"置信度\": 0.0\n            },\n            {\n                \"二级标签\": \"业绩亏损\",\n                \"行为体\": \"海南高速\",\n                \"行业\": \"\",\n                \"改写标题\": \"\",\n                \"摘要\": \"受《一饭封神》节目带动及暑期旅游热潮影响，7-8月香港餐饮业微信支付交易笔数同比增长35%，消费显著回暖。\",\n                \"判断依据\": \"资讯指出今年7-8月香港餐饮消费因内地游客赴港‘打卡’而显著增长，属于暑假期间消费数据明显高于日常水平的情形。\",\n                \"置信度\": \"0.0\"\n            },\n            {\n                \"二级标签\": \"业绩亏损\",\n                \"行为体\": \"成都高速\",\n                \"行业\": \"\",\n                \"改写标题\": \"\",\n                \"摘要\": \"受《一饭封神》节目带动及暑期旅游热潮影响，7-8月香港餐饮业微信支付交易笔数同比增长35%，消费显著回暖。\",\n                \"判断依据\": \"资讯指出今年7-8月香港餐饮消费因内地游客赴港‘打卡’而显著增长，属于暑假期间消费数据明显高于日常水平的情形。\",\n                \"置信度\": \"0.0\"\n            }\n        ]"    
    gt = "[\n      {\n        \"一级标签\": \"行业/产业趋势\",\n        \"行为体\": \"\",\n        \"二级标签\": \"其他行业/产业趋势\",\n        \"判断依据\": \"电气风电作为风电整机企业，上半年归母净利润为-2.8亿元，持续亏损，且存货周转天数高、负债率上升，反映企业盈利承压，行业整体面临风机价格低位、竞争加剧的困境，符合行业利润率持续下滑的特征。\",\n        \"置信度\": 0.0,\n        \"行业\": \"电力设备\",\n        \"改写标题\": \"\",\n        \"摘要\": \"国内风电市场海、陆风电市场竞争日益加剧，风机销售价格仍在低位，整机商的盈利空间面临巨大挑战。\"\n      },\n      {\n        \"一级标签\": \"财务风险\",\n        \"行为体\": \"电气风电\",\n        \"二级标签\": \"业绩亏损\",\n        \"判断依据\": \"电气风电上半年归母净利润为-2.8亿元，是五大风电整机上市公司中唯一亏损企业，明确呈现亏损状态。\",\n        \"置信度\": 0.0,\n        \"行业\": \"电力设备\",\n        \"改写标题\": \"\",\n        \"摘要\": \"作为规模最小的上市风电整机厂，电气风电上半年实现营收26.6亿元，同比增长118.6%，但归母净利润为-2.8亿元，仍未能扭转亏损局面。\"\n      },\n      {\n        \"一级标签\": \"财务风险\",\n        \"行为体\": \"电气火电\",\n        \"二级标签\": \"业绩亏损\",\n        \"判断依据\": \"电气风电上半年归母净利润为-2.8亿元，是五大风电整机上市公司中唯一亏损企业，明确呈现亏损状态。\",\n        \"置信度\": 0.0,\n        \"行业\": \"电力设备\",\n        \"改写标题\": \"\",\n        \"摘要\": \"作为规模最小的上市风电整机厂，电气风电上半年实现营收26.6亿元，同比增长118.6%，但归母净利润为-2.8亿元，仍未能扭转亏损局面。\"\n      },\n      {\n        \"一级标签\": \"财务风险\",\n        \"行为体\": \"电气风电\",\n        \"二级标签\": \"存货周转率过低\",\n        \"判断依据\": \"资讯提到电气风电存货周转天数远超同行，说明存货变现速度慢，符合‘存货周转率过低’的定义。\",\n        \"置信度\": 0.0,\n        \"行业\": \"电力设备\",\n        \"改写标题\": \"\",\n        \"摘要\": \"作为规模最小的上市风电整机厂，电气风电存货周转天数显著高于行业平均水平，存货积压严重，营运效率明显偏低。\"\n      }\n    ]"

    print(f"reward={ai_compute_score('upstream_dapo', input, gt, {'tag_group': '企业', 'primary_label': '市场统计'})}")

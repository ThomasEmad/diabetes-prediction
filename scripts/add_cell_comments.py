#!/usr/bin/env python3
"""Give every code cell in the simple notebook a one-line comment saying what it does."""
import json
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks" / "ckd_analysis_simple.ipynb"
nb = json.loads(NB.read_text())

COMMENTS = [
    ("import pandas as pd", "# المكتبات اللي هنستخدمها: pandas للجداول، sklearn للموديلات، matplotlib للرسم"),
    ("df = pd.read_csv", "# نقرا ملف الداتا"),
    ("df.head()", "# أول خمس صفوف، عشان نشوف شكل الداتا"),
    ("df.info()", "# أنواع الأعمدة وعدد القيم الموجودة في كل عمود"),
    ("df.describe().T", "# إحصاءات سريعة لكل عمود رقمي: المتوسط، الوسيط، أقل وأكبر قيمة"),
    ('df["class"].value_counts()', "# عدد المرضى في كل فئة: ckd ولا notckd"),
    ("missing = df.isna()", "# كام قيمة ناقصة في كل عمود"),
    ("numeric_cols = ", "# نفصل الأعمدة الرقمية عن الأعمدة النصية"),
    ('df.groupby("class")["hemo"]', "# متوسط الهيموجلوبين في كل فئة"),
    ("for label, group in df.groupby", "# رسم توزيع الهيموجلوبين للفئتين"),
    ('df.boxplot(column="hemo"', "# نفس الفكرة بس بصندوق يوضح المدى والتشتت"),
    ("corr = df[numeric_cols]", "# خريطة الارتباط: مين بيتحرك مع مين"),
    ('df.groupby("class")[numeric_cols]', "# متوسط كل المتغيرات لكل فئة، عشان نشوف الفرق"),
    ('df["class"] = df["class"].str.strip()', "# نشيل المسافات والتاب الزايدة من النصوص"),
    ("df.duplicated()", "# هل فيه صفوف مكررة؟"),
    ("df.dropna()", "# كام صف كامل بدون أي نقص؟"),
    ("q1 = df[", "# نحسب حدود القيم الشاذة في الكرياتينين"),
    ("X = df.drop", "# نفصل المدخلات X عن الهدف y ونقسمهم تدريب/اختبار"),
    ("X_train.isna()", "# النقص الموجود في جزء التدريب"),
    ("skewed = ", "# نملأ النقص: وسيط للأعمدة المائلة، متوسط للمتماثلة، والأكثر تكرارًا للنصية"),
    ("X_train = pd.get_dummies", "# نحول الأعمدة النصية إلى أعمدة 0/1"),
    ("X_test = X_test.reindex", "# نخلي التدريب والاختبار بنفس الأعمدة بالظبط"),
    ("X_train.describe().T", "# شكل الأرقام قبل الـscaling"),
    ("scaler = StandardScaler()", "# نقيّس الأرقام: كل عمود متوسطه صفر وانحرافه 1"),
    ("model = LogisticRegression", "# أول موديل: Logistic Regression"),
    ('print("precision:"', "# باقي المقاييس: precision و recall و F1"),
    ("cm = confusion_matrix", "# مصفوفة الالتباس: كام اتصحح وكام اتغلط"),
    ("print(classification_report", "# تقرير مفصّل لكل فئة"),
    ("tree = DecisionTreeClassifier", "# Decision Tree"),
    ("forest = RandomForestClassifier", "# Random Forest (bagging)"),
    ("knn = KNeighborsClassifier", "# KNN"),
    ("svm = SVC", "# SVM"),
    ("nb = GaussianNB", "# Naive Bayes"),
    ("boost = GradientBoostingClassifier", "# Gradient Boosting"),
    ("ada = AdaBoostClassifier", "# AdaBoost (boosting)"),
    ("voting = VotingClassifier", "# Voting: أكتر من موديل يصوتوا مع بعض"),
    ("predictions = {", "# جدول واحد يقارن كل الموديلات"),
    ("cv_model = LogisticRegression", "# Cross-validation بدل تقسيمة واحدة"),
    ("# The right way, in one line", None),
    ("# The wrong way:", None),
    ("proba = svm.predict_proba", "# منحنى ROC ومساحته AUC"),
    ("importance = pd.Series", "# أهم المتغيرات عند Random Forest"),
    ("importance.sort_values().tail", "# رسم أهم المتغيرات"),
    ("joblib.dump", "# نحفظ الموديل عشان نستخدمه بعدين"),
    ("df.to_csv", "# نحفظ الداتا بعد التنظيف"),
]

changed = 0
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    if not src.strip() or src.lstrip().startswith("#"):
        continue
    for key, comment in COMMENTS:
        if comment and src.startswith(key):
            cell["source"] = [comment + "\n"] + cell["source"]
            changed += 1
            break
NB.write_text(json.dumps(nb, indent=1))
print("commented", changed, "cells")

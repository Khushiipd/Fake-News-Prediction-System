import pandas as pd
import numpy as np
import re
import string

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier


# 1️⃣ Load Dataset
data_fake = pd.read_csv('data/Fake.csv')
data_true = pd.read_csv('data/True.csv')


# 2️⃣ Add Class Column
data_fake['class'] = 0
data_true['class'] = 1

# 3️⃣ Merge Datasets
data = pd.concat([data_fake, data_true], axis=0)

# 4️⃣ Drop Unnecessary Columns
data = data.drop(['title', 'subject', 'date'], axis=1)

# 5️⃣ Shuffle Data
data = data.sample(frac=1)
data.reset_index(drop=True, inplace=True)

# 6️⃣ Text Cleaning Function
def wordopt(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r"\W", " ", text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\W*\d\W*', '', text)
    return text


data['text'] = data['text'].apply(wordopt)

# 7️⃣ Define X and Y
x = data['text']
y = data['class']

# 8️⃣ Train Test Split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25)

# 9️⃣ Convert Text to Numbers (TF-IDF)
vectorization = TfidfVectorizer()
xv_train = vectorization.fit_transform(x_train)
xv_test = vectorization.transform(x_test)

# 🔟 Logistic Regression
LR = LogisticRegression()
LR.fit(xv_train, y_train)
pred_lr = LR.predict(xv_test)
print("Logistic Regression\n", classification_report(y_test, pred_lr))

# Decision Tree
DT = DecisionTreeClassifier()
DT.fit(xv_train, y_train)
pred_dt = DT.predict(xv_test)
print("Decision Tree\n", classification_report(y_test, pred_dt))

# Gradient Boosting
GB = GradientBoostingClassifier()
GB.fit(xv_train, y_train)
pred_gb = GB.predict(xv_test)
print("Gradient Boosting\n", classification_report(y_test, pred_gb))

# Random Forest
RF = RandomForestClassifier()
RF.fit(xv_train, y_train)
pred_rf = RF.predict(xv_test)
print("Random Forest\n", classification_report(y_test, pred_rf))


# 🔹 Manual Testing Function
def output_label(n):
    if n == 0:
        return "Fake News"
    else:
        return "Not A Fake News"

def manual_testing(news):
    testing_news = {"text": [news]}
    new_def_test = pd.DataFrame(testing_news)
    new_def_test["text"] = new_def_test["text"].apply(wordopt)
    new_xv_test = vectorization.transform(new_def_test["text"])

    pred_LR = LR.predict(new_xv_test)
    pred_DT = DT.predict(new_xv_test)
    pred_GB = GB.predict(new_xv_test)
    pred_RF = RF.predict(new_xv_test)

    print("\nLR Prediction:", output_label(pred_LR[0]))
    print("DT Prediction:", output_label(pred_DT[0]))
    print("GB Prediction:", output_label(pred_GB[0]))
    print("RF Prediction:", output_label(pred_RF[0]))


# 🔹 Take Input from User
news = input("Enter News Text: ")
manual_testing(news)

# Fake vs Real News Classification

## Overview

This project focuses on the automatic classification of news articles as **fake** or **real** using classical **machine learning** techniques for text classification.

The project was developed in the context of the **INF5103 – Concepts statistiques pour la science des données** course at **Université du Québec en Outaouais (UQO)**.

The goal was to compare different **text vectorization methods** and **supervised classification models** in order to identify which combination performs best for fake news detection.

---

## Objective

The main objective of this project is to detect whether a news article is fake or real using supervised machine learning.

To achieve this, we compared:
- multiple **text representation methods**
- multiple **classification models**
- several **evaluation metrics**

This project also highlights how the choice of vectorization method can influence model performance in text classification tasks.

---

## Dataset

The dataset used in this project comes from Kaggle's **Fake and real news dataset**.

It is based on two files:
- one file containing **fake news**
- one file containing **real news**

To adapt the data for supervised learning:
- a binary target column called `f_or_t` was added
- `0` represents fake news
- `1` represents real news

The two files were then merged into a single dataset for training and evaluation.

---

## Preprocessing

Before training the models, the text data was cleaned and standardized.

The preprocessing steps included:
- combining the **title** and **text** columns into a single input
- converting text to lowercase
- removing URLs
- removing punctuation and some special characters
- reducing multiple spaces
- removing exact duplicates based on title and article text

These steps helped reduce noise and improve the consistency of the text representation.

---

## Text Vectorization Methods

Two text transformation methods were compared:

### 1. CountVectorizer
A Bag-of-Words representation based on term frequencies in each document.

### 2. TF-IDF
A weighted representation that gives more importance to words that are frequent in a document but less frequent across the full corpus.

The purpose of this comparison was to evaluate whether a simple count-based representation or a weighted representation performs better on this dataset.

---

## Machine Learning Models

The following supervised learning models were tested:

- **Multinomial Naive Bayes**
- **Logistic Regression**
- **LinearSVC**
- **Random Forest** *(tested in the TF-IDF part as an additional comparison model)*

---

## Evaluation Metrics

The models were evaluated using:
- **Accuracy**
- **Precision**
- **Recall**
- **F1-score**
- **Confusion Matrix**

These metrics were used to compare both the overall performance and the balance of predictions.

---

## Results

The experiments showed that the best-performing models were the **linear models**, especially:

- **LinearSVC + CountVectorizer** → **Accuracy: 0.9955**
- **Logistic Regression + CountVectorizer** → **Accuracy: 0.9953**
- **LinearSVC + TF-IDF** → **Accuracy: 0.9948**

Other results:
- **Naive Bayes + CountVectorizer** → **Accuracy: 0.9542**
- **Naive Bayes + TF-IDF** → **Accuracy: 0.9398**
- **Random Forest + TF-IDF** → **Accuracy: 0.9733**

### Main conclusion
The best combination in this project was:

**CountVectorizer + LinearSVC**

This means that, for this dataset, a simple count-based representation performed slightly better than TF-IDF with the tested models.

---

## Project Pipeline

The methodology followed this general pipeline:

1. Load the Kaggle dataset  
2. Label fake and real news  
3. Merge the two files into one dataset  
4. Clean the text data  
5. Split into training and test sets  
6. Handle class imbalance  
7. Apply text vectorization  
8. Train machine learning models  
9. Evaluate and compare results  

---

## Tools and Libraries

This project was implemented in **Python** using **Google Colab**.

Main libraries used:
- `pandas`
- `scikit-learn`
- `matplotlib`

---

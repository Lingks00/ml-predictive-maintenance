<div align="center">

# Machine-Failure Prediction (Predictive Maintenance ML)

**Predicting machine failure from industrial sensor data, from domain analysis through to model comparison.**

<img src="https://img.shields.io/badge/MATLAB-0076A8?style=flat" /> <img src="https://img.shields.io/badge/Orange-F97316?style=flat" /> <img src="https://img.shields.io/badge/Classification-2563EB?style=flat" /> <img src="https://img.shields.io/badge/Regression-7C3AED?style=flat" /> <img src="https://img.shields.io/badge/Predictive%20Maintenance-059669?style=flat" />

*ACS341 Machine Intelligence, individual assignment · BEng Mechatronic and Robotic Engineering · The University of Sheffield · by **Lau Ling Kei***

<img src="figures/SVM%20temp%20and%20tool%20wear%20.png" alt="SVM decision regions: temperature vs tool wear" width="760" />
<br/><sub>SVM decision regions for machine failure on process temperature vs. tool wear</sub>

</div>

---

## Overview

A visual walkthrough of my machine-learning coursework: given sensor readings from a milling machine (air and process temperature, rotational speed, torque, tool wear and product type), **predict whether the machine will fail**.

## 1. Understand the domain

Before modelling, I researched what actually drives failure in machining: **torque, rotational speed and tool wear**, with temperature as a secondary signal. That guided which features to keep.

## 2. Prepare the data

- Cleaned and encoded the data (product type, failure label).
- **Balanced the classes**, because failures are rare and a model that always predicts "no failure" would look deceptively accurate.
- Split into training and test sets (`matlab/split_train_test.m`, `matlab/data_statistics.m`).

## 3. Regression and the bias–variance trade-off

I fitted polynomial models of increasing degree and used **learning curves** to see when the model starts to over-fit.

<table>
<tr>
<td width="50%"><img src="figures/2nd%20degree%20regression%20learning%20curve.png" /><br/><sub>Learning curve: 2nd-degree model</sub></td>
<td width="50%"><img src="figures/3rd%20degree%20regression%20learning%20curve.png" /><br/><sub>Learning curve: 3rd-degree model</sub></td>
</tr>
</table>

## 4. Classification

I built four classifiers as **Orange** pipelines and in MATLAB: **logistic regression, SVM, decision tree and a neural network**.

<table>
<tr>
<td width="50%"><img src="figures/Pipeline%20decision%20tree.png" /><br/><sub>Orange pipeline</sub></td>
<td width="50%"><img src="figures/Logistic%20regress%20temp%20and%20tool%20wear%20.png" /><br/><sub>Logistic regression decision regions</sub></td>
</tr>
<tr>
<td width="50%"><img src="figures/SVM%20temp%20and%20tool%20wear%20.png" /><br/><sub>SVM decision regions</sub></td>
<td width="50%"><img src="figures/Neural%20network%20temp%20and%20tool%20wear%20.png" /><br/><sub>Neural network decision regions</sub></td>
</tr>
</table>

## 5. Evaluate and compare

I compared the models with confusion matrices, precision and recall, and **ROC / AUC**, rather than accuracy alone.

<table>
<tr>
<td width="50%"><img src="figures/Task%208%20comparism%20.png" /><br/><sub>Model comparison</sub></td>
<td width="50%"><img src="figures/ROC%20of%20linear%20regress.png" /><br/><sub>ROC curve</sub></td>
</tr>
</table>

**What I found:** the **SVM and the neural network** separated failures best. They captured the non-linear boundary between healthy and failing machines that linear models miss, at the cost of being less interpretable than a decision tree.

## Repository structure

```
matlab/    Data statistics, train/test split, regression and over/under-fitting scripts
orange/    Orange Data Mining pipeline (.ows)
figures/   Result plots
```

## Data

The data isn't included here. It follows the schema of the public **AI4I 2020 Predictive Maintenance Dataset** (UCI Machine Learning Repository), which you can use to run the scripts.

## Tech

MATLAB · Orange Data Mining · logistic regression, SVM, decision trees, neural networks · ROC / AUC

## License

© 2022 Lau Ling Kei. All rights reserved. Shared for portfolio viewing only; see [LICENSE](LICENSE).

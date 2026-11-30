import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
def confusion_calculate(pred_label,truth_label):
	label_1 = 0
	label_11 = 0
	label_2 = 0
	for i in pred_label:
		if i == 1:
			label_1 += 1
		elif i == -1:
			label_11 += 1
		elif i == 2:
			label_2 += 1
	len_truth = len(truth_label)
	probability_label_1 = label_1/len_truth
	probability_label_11 = label_11/len_truth
	probability_label_2 = label_2/len_truth
	print(label_11,label_1,label_2)
	return probability_label_1 , probability_label_11 , probability_label_2

def confusion_matrix_our(results,truth):
	test_preds1 = results.view(-1).cpu().detach().numpy()
	for i,j in enumerate(test_preds1):
		if -1 < j < 0:
			test_preds1[i] = -1
		if 0 < j < 1:
			test_preds1[i] = 1
	test_preds1 = np.clip(test_preds1, a_min=-1., a_max=2.)
	test_preds = np.around(test_preds1)
	test_truth = truth.view(-1).cpu().detach().numpy()
	label_1 = np.array([i for i, e in enumerate(test_truth) if e == 1 ])
	label_11 = np.array([i for i, e in enumerate(test_truth) if e == -1 ])
	label_2 = np.array([i for i, e in enumerate(test_truth) if e == 2 ])

	truth_label_1 = test_truth[label_1]
	truth_label_11 = test_truth[label_11]
	truth_label_2 = test_truth[label_2]
	#print(len(truth_label_1),len(truth_label_11),len(truth_label_2))
	pred_label_1 = test_preds[label_1]
	pred_label_11 = test_preds[label_11]
	pred_label_2 = test_preds[label_2]
	print('true label 11:')
	true_11_label_1 , true_11_label_11 , true_11_label_2 = confusion_calculate(pred_label_11,truth_label_11)
	print('true_11_label_11 {:5.4f} | true_11_label_1 {:5.4f} | true_11_label_2 {:5.4f} '.format(true_11_label_11 , true_11_label_1 , true_11_label_2))
	print('true label 1:')
	true_1_label_1 , true_1_label_11 , true_1_label_2 = confusion_calculate(pred_label_1,truth_label_1)
	print('true_1_label_11 {:5.4f} | true_1_label_1 {:5.4f} | true_1_label_2 {:5.4f} '.format(true_1_label_11 , true_1_label_1 , true_1_label_2))
	print('true label 2:')
	true_2_label_1 , true_2_label_11 , true_2_label_2 = confusion_calculate(pred_label_2,truth_label_2)
	print('true_2_label_11 {:5.4f} | true_2_label_1 {:5.4f} | true_2_label_2 {:5.4f} '.format(true_2_label_11 , true_2_label_1 , true_2_label_2))
	sklearn_matrix = confusion_matrix(test_truth,test_preds)
	print(sklearn_matrix)
	plt.matshow(sklearn_matrix, cmap=plt.cm.Reds)
	for i in range(len(sklearn_matrix)):
		for j in range(len(sklearn_matrix)):
			plt.annotate(sklearn_matrix[j, i], xy=(i, j), horizontalalignment='center', verticalalignment='center')
	plt.ylabel('True label')
	plt.xlabel('Predicted label')
	plt.show()
	return 


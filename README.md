# DL-P2
 
| Date      | Task                                                                                          | Description                                                                                                                  | Completion |
|-----------|-----------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------|------------|
| Nov 22nd  | Begin Literature Review                                                                       | Review literature on autoencoders, focusing on stacked autoencoders and their applications in feature extraction.            | [ X]        |
| Nov 23rd  | Setup Computational Environment & Acquire Data                                                | Setup necessary tools (e.g., Python, TensorFlow) and acquire datasets like Kuzushiji-MNIST.                                  | [X ]        |
| Nov 24th  | Coding: Implement SAE                                                                         | Implement the SAE with 5 hidden layers, train on the dataset, and test reconstruction accuracy.                             | [ ]        |
| Nov 25th  | Add Supervised Classifier                                                                     | Develop a supervised classifier using bottleneck features and evaluate initial classification accuracy.                     | [ ]        |
| Nov 26th  | Implement Penalty Function                                                                    | Code and test the modified loss function with a penalty for enhanced discrimination in the latent space.                    | [ ]        |
| Nov 27th  | Generate and Test on New Images                                                               | Generate new images with added noise, use the decoder, and evaluate the classification robustness on these images.          | [ ]        |
| Nov 28th  | Perform Comprehensive Evaluations                                                             | Compare network sizes and classification results, use confusion matrices, and document computational time and resource use. | [ ]        |
| Nov 29th  | Finalize Report                                                                               | Write and review the methodology, results, discussion sections, and ensure clarity and coherence in the report.             | [ ]        |


## 11_22_2024 Meeting Notes and Hyperparameter Experimental Design

- SVM Coded and completed [X]
- Define more detailed system architecture for specifically part 2[x]

- Define hyperparameter table for:
	Part 1:
		- Best bottleneck Layer []
		- Comparison Between MLP And SAE + Classifier [X]
		- Bottleneck vs Performance plot Confusion Matrix [X]
	Part 2:
		- To check if targets are maximally discriminative, visualize the latent codes and ensure clusters are compact and separated
		- Distances:
			Euclidean
			Malanobis
			Polar?
		- K batch size
		- Lambda Parameter
		- Validate the Selection of Lambda and R in a 3D space in Training
		- Contour or 3D plot w/ Gradient arrow
		- Questions:
			- Defining target directions for latent codes
			- order of presentation of samples and integration with the training of the SAE
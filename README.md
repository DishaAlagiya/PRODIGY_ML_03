PRODIGY_ML_03 - Cat vs Dog Classification using SVM

Project Objective:-
This project implements a Support Vector Machine (SVM) model to classify images of cats and dogs using the Kaggle Cat & Dog dataset(https://www.kaggle.com/datasets/tongpython/cat-and-dog).


The workflow includes:-
1. Preprocessing images → extracting HOG (Histogram of Oriented Gradients) features.
2. Training an SVM classifier on the preprocessed data.
3. Predicting on the test dataset, saving results to CSV, and displaying a sample output.



Folder Structure:-
PRODIGY_ML_03/
│── data/                 # Raw dataset (training_set & test_set)
│   ├── training_set/
│   │    ├── cats/
│   │    └── dogs/
│   └── test_set/
│        ├── cats/
│        └── dogs/
│
│── processed/            # Preprocessed .npy files (features & labels)
│── models/               # Saved trained SVM model
│── src/                  # Source code
│   ├── preprocess.py     # Preprocess & save features
│   ├── train_model.py    # Train SVM and save model
│   └── predict.py        # Run predictions & save results to CSV
│
│── predictions.csv       # Predictions generated after running predict.py
│── requirements.txt      # Dependencies
│── README.md             # Project documentation



Installation & Setup :-

1. Clone the repository
git clone https://github.com/your-username/PRODIGY_ML_03.git
cd PRODIGY_ML_03

2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

3. Install dependencies
pip install -r requirements.txt




Usage:-
1. Preprocess Data: Run preprocessing to extract HOG features and save them as .npy
>>python src/preprocess.py

2. Train the Model: Train the SVM classifier and save it inside models/model.pkl
>>python src/train_model.py

3. Run Predictions: Generate predictions on test data, save results to predictions.csv, and display a sample in console
>>python src/predict.py

Sample Output:-
Console (first 10–15 predictions):

 Sample Predictions (first 15):
   Actual  Predicted
0   Cat      Cat
1   Dog      Dog
2   Dog      Cat
3   Cat      Cat
4   Dog      Dog


CSV File (predictions.csv):-
Actual	Predicted
Cat	        Cat
Dog	        Dog
Cat	        Dog
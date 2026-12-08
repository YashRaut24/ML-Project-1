from pickle import load
import pandas as pd

f = open("CountVector3.pkl","rb")
cv = load(f)
f.close()

f= open("RestModel.pkl","rb")
model = load(f)
f.close()

data = pd.read_csv("test.tsv",sep="\t")
review = data["Review"]
vector_review = cv.transform(review)
result = model.predict(vector_review)

data["Prediction"] = result
print(data)

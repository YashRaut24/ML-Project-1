import re
from pickle import load

f = open("CountVector1.pkl","rb")
cv = load(f)
f.close()

f = open("LangModel.pkl","rb")
model = load(f)
f.close()

def clean_function(text):
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'http\S+|www\S+|@\S+', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

text = input("Enter your text: ")
clean_text = clean_function(text)
vector_text = cv.transform([clean_text])

result = model.predict(vector_text)
print(result)
from pickle import load

f = open("CountVector2.pkl","rb")
cv = load(f)
f.close()

f= open("NewsModel.pkl","rb")
model = load(f)
f.close()

text = input("Enter your news: ")
vector_text = cv.transform([text])

result = model.predict(vector_text)
print(result)

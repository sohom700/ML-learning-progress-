import pandas as pd
url = "https://raw.githubusercontent.com/codebasics/py/master/ML/3_gradient_descent/Exercise/test_scores.csv"
df=pd.read_csv(url)
def gradient_descent(x,y):
    temp_w=temp_b=0;
    iterations=1000;
    learning_rate=0.00015;
    m=len(x)
    for i in range(iterations):
        y_predicted = temp_w * x + temp_b
        cost= (1/(2 * m)) * sum([val ** 2 for val in (y_predicted - y)])
        dw= (1/m) * sum(x * (y_predicted - y))
        db= (1/m) * sum((y_predicted - y))
        temp_w=temp_w - (learning_rate * dw)
        temp_b=temp_b - (learning_rate * db)

        print("w = {}, b = {}, cost = {},  iterations = {}".format(temp_w,temp_b,cost,i))
x=df['math'].to_numpy()
y=df['cs'].to_numpy()

gradient_descent(x,y)
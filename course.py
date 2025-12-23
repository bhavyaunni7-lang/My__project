import streamlit 
import pandas 
import numpy
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score



data = pandas.read_csv("online_course.csv")
df = pandas.DataFrame(data)
df = df.drop(columns = ['UserID'],axis = 1)

le = LabelEncoder()
df["CourseCategory"] = le.fit_transform(df["CourseCategory"])

X = df.iloc[:,0:-1]
y = df.iloc[:,-1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = KNeighborsClassifier()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(accuracy_score(y_test, y_pred))



streamlit.title("🎓 Course Completion Predictor")

streamlit.write("Enter the streamlit student details below to check if they are likely to complete the course.")

course_cat = streamlit.number_input("Course Category", min_value=0)
time_spent = streamlit.number_input("Time Spent on Course")
videos = streamlit.number_input("Videos Watched", min_value=0)
quizzes = streamlit.number_input("Quizzes Taken", min_value=0)
quiz_score = streamlit.number_input("Quiz Score")
completion_rate = streamlit.number_input("Completion Rate")
device_type = streamlit.selectbox("Device Type (0 = Mobile, 1 = Computer)", [0, 1])


if streamlit.button("Predict"):
    user_data = numpy.array([[course_cat, time_spent, videos, quizzes,
                           quiz_score, completion_rate, device_type]])
    print(user_data)
    user_data_scaled = scaler.transform(user_data)
    prediction = model.predict(user_data_scaled)
    print(prediction)
    if prediction[0] == 1:
        streamlit.success("✔ Student is LIKELY to complete the course.")
    else:
        streamlit.error("✘ Student is NOT likely to complete the course.")
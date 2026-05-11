import streamlit as st
import pickle
import matplotlib.pyplot as plt

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Page config
st.set_page_config(page_title="AI Sentiment Analysis", page_icon="😊")

# Title
st.title("🧠 AI Sentiment Analysis System")

st.write("Analyze customer reviews and detect sentiment using Machine Learning.")

# User input
text = st.text_area("✍ Enter your text here")

# Predict button
if st.button("Analyze Sentiment"):

    # Transform text
    vec = vectorizer.transform([text])

    # Predict
    prediction = model.predict(vec)[0]

    # Probability
    probability = model.predict_proba(vec).max() * 100

    # Results
    if prediction == "positive":
        st.success(f"😊 Positive Sentiment")
    elif prediction == "negative":
        st.error(f"😡 Negative Sentiment")
    else:
        st.warning(f"😐 Neutral Sentiment")

    st.subheader(f"Confidence Score: {probability:.2f}%")

    # Pie chart
    labels = ['Confidence', 'Remaining']
    values = [probability, 100 - probability]

    fig, ax = plt.subplots()
    ax.pie(values, labels=labels, autopct='%1.1f%%')

    st.pyplot(fig)

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Python, NLP & Machine Learning")
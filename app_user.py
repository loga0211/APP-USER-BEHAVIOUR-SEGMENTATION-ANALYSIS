
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="App User Segments", page_icon="📱", layout="wide")
st.title("App User Behavior Segmentation")
st.write("We grouped 50,000 app users by how they use the app. Use the sidebar and the controls to explore.")

features = [
    "sessions_per_week", "avg_session_duration_min", "daily_active_minutes",
    "feature_clicks_per_session", "notifications_opened_per_week",
    "in_app_search_count", "pages_viewed_per_session",
    "days_since_last_login", "engagement_score",
]
order = ["Long-Session Users", "Long-Absent Users", "Deep Browsers", "Shallow Browsers"]
tests = {
    "Long-Session Users": "Loyalty reward or Premium upgrade offer",
    "Long-Absent Users": "Simple return reminder",
    "Deep Browsers": "Relevant content recommendations",
    "Shallow Browsers": "Onboarding tips and feature highlights",
}


# ---------------------------------------------------------------
# STEP 1: build the segments once (cache = remember the answer)
# ---------------------------------------------------------------
@st.cache_data
def make_segments():
    df = pd.read_csv("app_user_behavior_dataset.csv")
    df["rating_given"] = df["rating_given"].fillna(df["rating_given"].median())
    bad = df["days_since_last_login"] > df["account_age_days"]
    df.loc[bad, "days_since_last_login"] = df.loc[bad, "account_age_days"]

    X = StandardScaler().fit_transform(df[features])
    df["cluster"] = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(X)

    avg = df.groupby("cluster")[features].mean()
    names = {}
    c = avg["avg_session_duration_min"].idxmax(); names[c] = "Long-Session Users"; avg = avg.drop(index=c)
    c = avg["days_since_last_login"].idxmax();    names[c] = "Long-Absent Users";  avg = avg.drop(index=c)
    c = avg["pages_viewed_per_session"].idxmax(); names[c] = "Deep Browsers";      avg = avg.drop(index=c)
    names[avg.index[0]] = "Shallow Browsers"

    df["segment"] = df["cluster"].map(names)
    df["suggested_test"] = df["segment"].map(tests)
    return df


df = make_segments()

# ---------------------------------------------------------------
# STEP 2: sidebar filters (everything below reacts to these)
# ---------------------------------------------------------------
st.sidebar.header("Filters")
plans = st.sidebar.multiselect("Plan", sorted(df["subscription_type"].unique()),
                               default=sorted(df["subscription_type"].unique()))
countries = st.sidebar.multiselect("Country", sorted(df["country"].unique()),
                                   default=sorted(df["country"].unique()))
days_limit = st.sidebar.slider("Count a user as 'away' after (days)", 7, 44, 30)

view = df[df["subscription_type"].isin(plans) & df["country"].isin(countries)]
if view.empty:
    st.warning("No users match these filters. Choose at least one plan and one country.")
    st.stop()

# ---------------------------------------------------------------
# STEP 3: key numbers
# ---------------------------------------------------------------
c1, c2, c3 = st.columns(3)
c1.metric("Users shown", f"{len(view):,}", f"{len(view)/len(df)*100:.0f}% of all users", delta_color="off")
c2.metric("Segments", view["segment"].nunique())
away = (view["days_since_last_login"] >= days_limit).sum()
c3.metric(f"No login for {days_limit}+ days", f"{away:,}", f"{away/len(view)*100:.0f}% of shown users", delta_color="off")

# ---------------------------------------------------------------
# STEP 4: tabs, one topic each
# ---------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(["📊 Segments", "🔍 Compare a feature", "👤 One customer", "📥 Download a list"])

with tab1:
    st.subheader("Users in each segment")
    counts = view["segment"].value_counts().reindex(order).fillna(0).reset_index()
    counts.columns = ["Segment", "Users"]
    st.plotly_chart(px.bar(counts, x="Segment", y="Users", text="Users"), width="stretch")

    st.subheader("What each segment looks like")
    table = view.groupby("segment")[["avg_session_duration_min", "pages_viewed_per_session",
                                     "days_since_last_login"]].mean().round(1).reindex(order)
    st.dataframe(table, width="stretch")
    st.caption("Only these three behaviours really differ between the segments.")

with tab2:
    st.subheader("Pick a feature and compare the segments")
    feature = st.selectbox("Feature", features, index=1)
    chart = st.radio("Chart type", ["Box plot", "Average bar"], horizontal=True)
    if chart == "Box plot":
        fig = px.box(view, x="segment", y=feature, color="segment", category_orders={"segment": order})
    else:
        avg_bar = view.groupby("segment")[feature].mean().reindex(order).reset_index()
        fig = px.bar(avg_bar, x="segment", y=feature, text_auto=".1f")
    st.plotly_chart(fig, width="stretch")
    st.caption("If the segments look the same, that feature does not separate them. "
               "Try engagement_score, then avg_session_duration_min.")

with tab3:
    st.subheader("Look up one customer")
    uid = st.number_input("User ID", min_value=int(df["user_id"].min()),
                          max_value=int(df["user_id"].max()), value=int(df["user_id"].min()))
    person = df[df["user_id"] == uid].iloc[0]
    st.success(f"User {uid} is in: {person['segment']}")
    st.write(f"Plan: **{person['subscription_type']}**  |  Country: **{person['country']}**  |  "
             f"Device: **{person['device_type']}**")
    st.write(f"Suggested test: **{person['suggested_test']}**")
    compare = pd.DataFrame({
        "this user": person[features].astype(float),
        "segment average": df[df["segment"] == person["segment"]][features].mean(),
    }).round(1)
    st.dataframe(compare, width="stretch")

with tab4:
    st.subheader("Get the user list for a segment")
    choice = st.selectbox("Segment", order)
    people = view[view["segment"] == choice][["user_id", "segment", "subscription_type",
                                                "country", "suggested_test"]]
    st.write(f"{len(people):,} users. Suggested test: **{tests[choice]}**")
    if st.checkbox("Show the first 20 users"):
        st.dataframe(people.head(20), hide_index=True, width="stretch")
    st.download_button("Download this list (CSV)", people.to_csv(index=False),
                       file_name="segment_users.csv")

st.info("Please remember: the groups overlap (silhouette score about 0.08). "
        "Treat them as ideas to test with small A/B tests, not as proven customer types.")
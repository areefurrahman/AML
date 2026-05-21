from flask import Flask, render_template, request
import pandas as pd
import os


from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():

    file = request.files['file']

    if file:

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)

        file.save(filepath)

        dataset = pd.read_csv(filepath)


        dataset = dataset.dropna()
        dataset = dataset.select_dtypes(include='number')



        X = dataset[['Hours']]
        y = dataset['Marks']

        X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
        )

        model = LinearRegression()
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        plt.style.use('dark_background')
        plt.figure(figsize=(6, 4))

        plt.scatter(
            X_test,
            y_test,
            color='white',
            label='Actual Data'
        )

        plt.plot(
            X_test,
            y_pred,
            color='cyan',
            label='Regression Line'
        )

        plt.xlabel('Hours')
        plt.ylabel('Marks')
        plt.title('Linear Regression')

        plt.legend()

        plt.grid(True)

        plt.savefig('static/plots/regression.png')

        plt.close()

        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)



        # KMeans Clustering
        # Use two columns
        X_kmeans = dataset[['Hours', 'Attendance']]

        kmeans = KMeans(n_clusters=3)

        dataset['KMeans_Cluster'] = kmeans.fit_predict(X_kmeans)


        plt.figure(figsize=(6, 4))

        scatter = plt.scatter(
            dataset['Hours'],
            dataset['Attendance'],
            c=dataset['KMeans_Cluster'],
            cmap='viridis',
            label='Data Points'
        )

        plt.scatter(
            kmeans.cluster_centers_[:, 0],
            kmeans.cluster_centers_[:, 1],
            color='red',
            marker='*',
            s=200,
            label='Centroids'
        )

        plt.xlabel('Hours')
        plt.ylabel('Attendance')
        plt.title('KMeans Clustering')

        plt.legend()

        plt.grid(True)

        plt.savefig('static/plots/kmeans.png')

        plt.close()




        # DBSCAN Clustering
        # Create DBSCAN model
        dbscan = DBSCAN(eps=2, min_samples=2)

        dataset['DBSCAN_Cluster'] = dbscan.fit_predict(X_kmeans)

        plt.figure(figsize=(6, 4))

        plt.scatter(
            dataset['Hours'],
            dataset['Attendance'],
            c=dataset['DBSCAN_Cluster'],
            cmap='rainbow',
            label='Clusters'
        )

        plt.xlabel('Hours')
        plt.ylabel('Attendance')
        plt.title('DBSCAN Clustering')

        # plt.legend()
        plt.grid(True)
        plt.savefig('static/plots/dbscan.png')
        plt.close()




        table = dataset.to_html(classes='table', index=False)

        rows = dataset.shape[0]
        cols = dataset.shape[1]

        return render_template(
        'result.html',
        table=table,
        rows=rows,
        cols=cols,
        mse=mse,
        r2=r2
)


# Run app
if __name__ == '__main__':
    app.run(debug=True)
using Microsoft.ML;
using Microsoft.ML.Data;
using TextClassificationPOC.Models;

namespace TextClassificationPOC.Services
{
    public class SentimentService
    {
        private readonly MLContext _mlContext;
        private ITransformer? _model;
        private PredictionEngine<SentimentData, SentimentPrediction>? _predictionEngine;
        private readonly string _modelPath;
        private double _accuracy;
        private double _auc;
        private double _f1Score;
        private int _trainingRows;

        public SentimentService()
        {
            _mlContext = new MLContext(seed: 42);
            _modelPath = Path.Combine(Directory.GetCurrentDirectory(), "sentiment_model.zip");
        }

        public async Task<double> TrainModelAsync()
        {
            return await Task.Run(() =>
            {
                var dataPath = Path.Combine(Directory.GetCurrentDirectory(), "Data", "sentiment_data.csv");
                if (!File.Exists(dataPath))
                    throw new FileNotFoundException($"Training data not found at: {dataPath}");

                var data = _mlContext.Data.LoadFromTextFile<SentimentData>(
                    path: dataPath,
                    hasHeader: true,
                    separatorChar: ',');

                _trainingRows = (int)data.GetRowCount().GetValueOrDefault(0);

                var trainTestSplit = _mlContext.Data.TrainTestSplit(data, testFraction: 0.2, seed: 42);
                var trainData = trainTestSplit.TrainSet;
                var testData = trainTestSplit.TestSet;

                var dataProcessPipeline = _mlContext.Transforms.Text
                    .FeaturizeText(outputColumnName: "Features", inputColumnName: nameof(SentimentData.SentimentText));

                var trainer = _mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
                    labelColumnName: nameof(SentimentData.Sentiment),
                    featureColumnName: "Features",
                    maximumNumberOfIterations: 100);

                var trainingPipeline = dataProcessPipeline.Append(trainer);

                _model = trainingPipeline.Fit(trainData);

                var predictions = _model.Transform(testData);
                var metrics = _mlContext.BinaryClassification.Evaluate(
                    predictions,
                    labelColumnName: nameof(SentimentData.Sentiment));

                _accuracy = metrics.Accuracy * 100;
                _auc = metrics.AreaUnderRocCurve * 100;
                _f1Score = metrics.F1Score * 100;

                _mlContext.Model.Save(_model, trainData.Schema, _modelPath);

                _predictionEngine = _mlContext.Model.CreatePredictionEngine<SentimentData, SentimentPrediction>(_model);

                return _accuracy;
            });
        }

        public async Task<bool> LoadModelAsync()
        {
            if (!File.Exists(_modelPath))
                return false;

            return await Task.Run(() =>
            {
                try
                {
                    _model = _mlContext.Model.Load(_modelPath, out _);
                    _predictionEngine = _mlContext.Model.CreatePredictionEngine<SentimentData, SentimentPrediction>(_model);
                    return true;
                }
                catch
                {
                    return false;
                }
            });
        }

        public SentimentPrediction Predict(string text)
        {
            if (_predictionEngine == null)
                throw new InvalidOperationException("Model not trained or loaded. Please train the model first.");

            var input = new SentimentData { SentimentText = text.Trim() };
            return _predictionEngine.Predict(input);
        }

        public double GetAccuracy() => _accuracy;
        public double GetAUC() => _auc;
        public double GetF1Score() => _f1Score;
        public int GetTrainingRows() => _trainingRows;
        public bool IsModelLoaded() => _predictionEngine != null && _model != null;
    }
}
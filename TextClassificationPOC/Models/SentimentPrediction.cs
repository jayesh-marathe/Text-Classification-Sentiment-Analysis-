using Microsoft.ML.Data;

namespace TextClassificationPOC.Models
{
    public class SentimentPrediction
    {
        [ColumnName("PredictedLabel")]
        public bool Prediction { get; set; }

        public float Score { get; set; }

        [ColumnName("Probability")]
        public float Probability { get; set; }

        public string Sentiment => Prediction ? "Positive" : "Negative";

        public float ConfidencePercent => Probability * 100f;
    }
}
using Microsoft.ML.Data;

namespace TextClassificationPOC.Models
{
    public class SentimentData
    {
        [LoadColumn(0)]
        public string SentimentText { get; set; } = string.Empty;

        [LoadColumn(1)]
        public bool Sentiment { get; set; }
    }
}
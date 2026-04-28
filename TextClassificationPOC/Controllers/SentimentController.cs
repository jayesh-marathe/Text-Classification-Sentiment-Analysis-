using Microsoft.AspNetCore.Mvc;
using TextClassificationPOC.Services;
using TextClassificationPOC.Models;

namespace TextClassificationPOC.Controllers
{
    public class SentimentController : Controller
    {
        private readonly SentimentService _sentimentService;

        public SentimentController(SentimentService sentimentService)
        {
            _sentimentService = sentimentService;
        }

        public IActionResult Index()
        {
            ViewBag.IsModelLoaded = _sentimentService.IsModelLoaded();
            ViewBag.Accuracy = _sentimentService.GetAccuracy();
            ViewBag.AUC = _sentimentService.GetAUC();
            ViewBag.F1Score = _sentimentService.GetF1Score();
            ViewBag.TrainingRows = _sentimentService.GetTrainingRows();

            if (!_sentimentService.IsModelLoaded())
                ViewBag.Message = "Model not trained yet. Click 'Train Model' to begin.";

            return View();
        }

        [HttpPost]
        public async Task<IActionResult> TrainModel()
        {
            try
            {
                var accuracy = await _sentimentService.TrainModelAsync();
                TempData["Message"] = $"✅ Model trained successfully! Accuracy: {accuracy:F1}%";
                TempData["MessageType"] = "success";
            }
            catch (Exception ex)
            {
                TempData["Message"] = $"❌ Error training model: {ex.Message}";
                TempData["MessageType"] = "error";
            }

            return RedirectToAction(nameof(Index));
        }

        [HttpPost]
        public async Task<IActionResult> Predict(string text)
        {
            ViewBag.IsModelLoaded = _sentimentService.IsModelLoaded();
            ViewBag.Accuracy = _sentimentService.GetAccuracy();
            ViewBag.AUC = _sentimentService.GetAUC();
            ViewBag.F1Score = _sentimentService.GetF1Score();
            ViewBag.TrainingRows = _sentimentService.GetTrainingRows();

            if (string.IsNullOrWhiteSpace(text))
            {
                ViewBag.Error = "Please enter some text to analyze.";
                return View("Index");
            }

            try
            {
                if (!_sentimentService.IsModelLoaded())
                {
                    var loaded = await _sentimentService.LoadModelAsync();
                    if (!loaded)
                    {
                        ViewBag.Error = "Model not found. Please train the model first.";
                        return View("Index");
                    }
                    ViewBag.IsModelLoaded = true;
                }

                var prediction = _sentimentService.Predict(text);

                ViewBag.Prediction = prediction.Sentiment;
                ViewBag.Confidence = prediction.ConfidencePercent;
                ViewBag.Score = prediction.Score;
                ViewBag.Probability = prediction.Probability;
                ViewBag.Text = text;
            }
            catch (Exception ex)
            {
                ViewBag.Error = $"Prediction failed: {ex.Message}";
            }

            return View("Index");
        }
    }
}
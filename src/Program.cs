using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;

namespace GeneticRuleMinerApp
{
    public class Gene
    {
        public bool IsActive { get; set; }
        public double Low { get; set; }
        public double High { get; set; }

        public Gene(bool isActive, double low, double high)
        {
            IsActive = isActive;
            Low = low;
            High = high;
        }

        public Gene Clone()
        {
            return new Gene(IsActive, Low, High);
        }
    }

    public class RuleChromosome
    {
        public int FeatureCount { get; set; }
        public int TargetClass { get; set; }
        public List<Gene> Genes { get; set; }
        public double Fitness { get; set; }
        public double Precision { get; set; }
        public double Recall { get; set; }
        public int CoverageCount { get; set; }

        public RuleChromosome(int featureCount, int targetClass)
        {
            FeatureCount = featureCount;
            TargetClass = targetClass;
            Genes = new List<Gene>();
            Fitness = -1.0;
            Precision = 0.0;
            Recall = 0.0;
            CoverageCount = 0;
        }

        public double Complexity
        {
            get
            {
                if (FeatureCount <= 0) return 0.0;
                return (double)Genes.Count(g => g.IsActive) / FeatureCount;
            }
        }

        public RuleChromosome Clone()
        {
            RuleChromosome copy = new RuleChromosome(FeatureCount, TargetClass);
            copy.Fitness = this.Fitness;
            copy.Precision = this.Precision;
            copy.Recall = this.Recall;
            copy.CoverageCount = this.CoverageCount;
            copy.Genes = this.Genes.Select(g => g.Clone()).ToList();
            return copy;
        }
    }

    public class RuleEvaluator
    {
        private readonly double[][] _x;
        private readonly int[] _y;
        private readonly int _targetClass;
        private readonly int _nSamples;
        private readonly int _targetCount;

        public RuleEvaluator(double[][] x, int[] y, int targetClass)
        {
            _x = x;
            _y = y;
            _targetClass = targetClass;
            _nSamples = x.Length;
            _targetCount = y.Count(label => label == targetClass);
        }

        public void Evaluate(RuleChromosome chromosome, double w1 = 0.7, double w2 = 0.3, double w3 = 0.05, int minSupport = 3)
        {
            List<int> activeIndices = new List<int>();
            for (int j = 0; j < chromosome.Genes.Count; j++)
            {
                if (chromosome.Genes[j].IsActive)
                    activeIndices.Add(j);
            }

            if (activeIndices.Count == 0)
            {
                chromosome.Fitness = 0.0;
                chromosome.Precision = 0.0;
                chromosome.Recall = 0.0;
                chromosome.CoverageCount = 0;
                return;
            }

            int tp = 0;
            int fp = 0;

            for (int i = 0; i < _nSamples; i++)
            {
                bool matches = true;
                for (int a = 0; a < activeIndices.Count; a++)
                {
                    int j = activeIndices[a];
                    double val = _x[i][j];
                    Gene g = chromosome.Genes[j];
                    if (val < g.Low || val > g.High)
                    {
                        matches = false;
                        break;
                    }
                }

                if (matches)
                {
                    if (_y[i] == _targetClass) tp++;
                    else fp++;
                }
            }

            int coveredTotal = tp + fp;
            const double eps = 1e-7;
            double precision = (double)tp / (coveredTotal + eps);
            double recall = _targetCount > 0 ? (double)tp / (_targetCount + eps) : 0.0;
            double complexity = chromosome.Complexity;
            double penalty = tp < minSupport ? 1.0 : 0.0;

            chromosome.Precision = coveredTotal > 0 ? (double)tp / coveredTotal : 0.0;
            chromosome.Recall = _targetCount > 0 ? (double)tp / _targetCount : 0.0;
            chromosome.CoverageCount = coveredTotal;
            chromosome.Fitness = (w1 * precision) + (w2 * recall) - (w3 * complexity) - penalty;
            if (chromosome.Fitness < 0.0) chromosome.Fitness = 0.0;
        }
    }

    public class GeneticRuleMiner
    {
        private readonly int _nPop;
        private readonly int _nGen;
        private readonly double _pC;
        private readonly double _pM;
        private readonly int _tournK;
        private readonly double _w3Penalty;
        private readonly Random _rand;

        public GeneticRuleMiner(int nPop = 100, int nGen = 80, double pC = 0.85,
                                double pM = 0.15, int tournK = 3, double w3Penalty = 0.05, int seed = 42)
        {
            _nPop = nPop;
            _nGen = nGen;
            _pC = pC;
            _pM = pM;
            _tournK = tournK;
            _w3Penalty = w3Penalty;
            _rand = new Random(seed);
        }

        public RuleChromosome FindBestRule(double[][] x, int[] y, int targetClass, Tuple<double, double>[] ranges, bool verbose = false)
        {
            RuleEvaluator evaluator = new RuleEvaluator(x, y, targetClass);
            List<RuleChromosome> population = InitPopulation(x, y, targetClass, ranges, evaluator);
            if (population.Count == 0)
                return new RuleChromosome(ranges.Length, targetClass);

            RuleChromosome bestOverall = population.OrderByDescending(c => c.Fitness).First().Clone();

            for (int gen = 0; gen < _nGen; gen++)
            {
                population = population.OrderByDescending(c => c.Fitness).ToList();
                if (population[0].Fitness > bestOverall.Fitness)
                    bestOverall = population[0].Clone();

                if (verbose && (gen == 0 || gen == 20 || gen == 40 || gen == _nGen - 1))
                {
                    int activeCount = bestOverall.Genes.Count(g => g.IsActive);
                    Console.WriteLine(string.Format(CultureInfo.InvariantCulture,
                        "[INFO] Поколение {0}: Лучший фитнес = {1:F4} (Prec={2:F2}, Rec={3:F2}, Len={4})",
                        gen, bestOverall.Fitness, bestOverall.Precision, bestOverall.Recall, activeCount));
                }

                List<RuleChromosome> newPop = new List<RuleChromosome>();
                newPop.Add(population[0].Clone());
                if (population.Count > 1) newPop.Add(population[1].Clone());

                while (newPop.Count < _nPop)
                {
                    RuleChromosome p1 = TournamentSelect(population);
                    RuleChromosome p2 = TournamentSelect(population);

                    RuleChromosome c1, c2;
                    if (_rand.NextDouble() < _pC)
                    {
                        Tuple<RuleChromosome, RuleChromosome> pair = UniformCrossover(p1, p2);
                        c1 = pair.Item1;
                        c2 = pair.Item2;
                    }
                    else
                    {
                        c1 = p1.Clone();
                        c2 = p2.Clone();
                    }

                    Mutate(c1, ranges);
                    Mutate(c2, ranges);
                    evaluator.Evaluate(c1, w3: _w3Penalty);
                    evaluator.Evaluate(c2, w3: _w3Penalty);
                    newPop.Add(c1);
                    if (newPop.Count < _nPop) newPop.Add(c2);
                }
                population = newPop;
            }
            RuleChromosome lastBest = population.OrderByDescending(c => c.Fitness).First();
            if (lastBest.Fitness > bestOverall.Fitness) bestOverall = lastBest.Clone();
            return bestOverall;
        }

        private List<RuleChromosome> InitPopulation(double[][] x, int[] y, int targetClass,
                                                    Tuple<double, double>[] ranges, RuleEvaluator evaluator)
        {
            List<RuleChromosome> pop = new List<RuleChromosome>();
            List<int> posIndices = Enumerable.Range(0, y.Length).Where(i => y[i] == targetClass).ToList();
            if (posIndices.Count == 0) return pop;
            int nFeatures = ranges.Length;

            for (int i = 0; i < _nPop; i++)
            {
                RuleChromosome ch = new RuleChromosome(nFeatures, targetClass);
                int seedIdx = posIndices[_rand.Next(posIndices.Count)];
                double[] seedX = x[seedIdx];

                for (int j = 0; j < nFeatures; j++)
                {
                    bool isAct = _rand.NextDouble() < 0.4;
                    double span = (ranges[j].Item2 - ranges[j].Item1) * 0.25;
                    double low = Math.Max(ranges[j].Item1, seedX[j] - (_rand.NextDouble() * 0.95 + 0.05) * span);
                    double high = Math.Min(ranges[j].Item2, seedX[j] + (_rand.NextDouble() * 0.95 + 0.05) * span);
                    ch.Genes.Add(new Gene(isAct, low, high));
                }
                evaluator.Evaluate(ch, w3: _w3Penalty);
                pop.Add(ch);
            }
            return pop;
        }

        private RuleChromosome TournamentSelect(List<RuleChromosome> pop)
        {
            RuleChromosome best = pop[_rand.Next(pop.Count)];
            for (int i = 1; i < _tournK; i++)
            {
                RuleChromosome cand = pop[_rand.Next(pop.Count)];
                if (cand.Fitness > best.Fitness) best = cand;
            }
            return best;
        }

        private Tuple<RuleChromosome, RuleChromosome> UniformCrossover(RuleChromosome p1, RuleChromosome p2)
        {
            RuleChromosome c1 = p1.Clone();
            RuleChromosome c2 = p2.Clone();
            for (int j = 0; j < p1.FeatureCount; j++)
            {
                if (_rand.NextDouble() < 0.5)
                {
                    c1.Genes[j] = p2.Genes[j].Clone();
                    c2.Genes[j] = p1.Genes[j].Clone();
                }
            }
            return new Tuple<RuleChromosome, RuleChromosome>(c1, c2);
        }

        private void Mutate(RuleChromosome ch, Tuple<double, double>[] ranges)
        {
            for (int j = 0; j < ch.FeatureCount; j++)
            {
                if (_rand.NextDouble() < _pM)
                {
                    if (_rand.NextDouble() < 0.3)
                        ch.Genes[j].IsActive = !ch.Genes[j].IsActive;

                    double span = ranges[j].Item2 - ranges[j].Item1;
                    double shiftL = NextGaussian() * 0.05 * span;
                    double shiftU = NextGaussian() * 0.05 * span;
                    double newL = Clamp(ch.Genes[j].Low + shiftL, ranges[j].Item1, ranges[j].Item2);
                    double newU = Clamp(ch.Genes[j].High + shiftU, ranges[j].Item1, ranges[j].Item2);
                    if (newL > newU)
                    {
                        double tmp = newL;
                        newL = newU;
                        newU = tmp;
                    }
                    ch.Genes[j].Low = newL;
                    ch.Genes[j].High = newU;
                }
            }
        }

        private static double Clamp(double val, double min, double max)
        {
            if (val < min) return min;
            if (val > max) return max;
            return val;
        }

        private double NextGaussian()
        {
            double u1 = 1.0 - _rand.NextDouble();
            double u2 = 1.0 - _rand.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
        }
    }

    public class SequentialCoveringClassifier
    {
        public List<RuleChromosome> RuleBase { get; set; }
        public int DefaultClass { get; private set; }

        public SequentialCoveringClassifier()
        {
            RuleBase = new List<RuleChromosome>();
            DefaultClass = 0;
        }

        public void Train(double[][] x, int[] y, Tuple<double, double>[] ranges,
                  double minPrecision = 0.80, int maxRulesPerClass = 5, bool verbose = false)
        {
            RuleBase.Clear();

            const int minSupport = 3;

            List<int> classes = y.Distinct().OrderBy(c => c).ToList();
            DefaultClass = y.GroupBy(c => c).OrderByDescending(g => g.Count()).First().Key;

            GeneticRuleMiner miner = new GeneticRuleMiner();

            foreach (int c in classes)
            {
                List<int> curIndices = Enumerable.Range(0, x.Length).ToList();
                int ruleCount = 0;

                while (ruleCount < maxRulesPerClass)
                {
                    int posRemaining = curIndices.Count(i => y[i] == c);

                    if (posRemaining < minSupport)
                        break;

                    double[][] subX = curIndices.Select(i => x[i]).ToArray();
                    int[] subY = curIndices.Select(i => y[i]).ToArray();

                    RuleChromosome bestRule = miner.FindBestRule(
                        subX, subY, c, ranges, verbose && ruleCount == 0
                    );

                    if (bestRule.Precision < minPrecision || bestRule.CoverageCount == 0)
                        break;

                    int truePositives = 0;

                    for (int i = 0; i < subX.Length; i++)
                    {
                        if (subY[i] == c && Matches(bestRule, subX[i]))
                            truePositives++;
                    }

                    if (truePositives < minSupport)
                        break;

                    RuleBase.Add(bestRule);
                    ruleCount++;

                    List<int> nextIndices = new List<int>();

                    foreach (int idx in curIndices)
                    {
                        bool matches = Matches(bestRule, x[idx]);

                        if (matches && y[idx] == c)
                            continue;

                        nextIndices.Add(idx);
                    }

                    curIndices = nextIndices;
                }
            }
        }

        public int Predict(double[] xSample)
        {
            List<RuleChromosome> matched = new List<RuleChromosome>();
            for (int i = 0; i < RuleBase.Count; i++)
            {
                if (Matches(RuleBase[i], xSample))
                    matched.Add(RuleBase[i]);
            }

            if (matched.Count == 0)
                return DefaultClass;

            RuleChromosome bestMatched = matched
                .OrderByDescending(r => r.Precision)
                .ThenByDescending(r => r.CoverageCount)
                .First();
            return bestMatched.TargetClass;
        }

        public static bool Matches(RuleChromosome rule, double[] x)
        {
            for (int j = 0; j < rule.Genes.Count; j++)
            {
                Gene g = rule.Genes[j];
                if (g.IsActive && (x[j] < g.Low || x[j] > g.High))
                    return false;
            }
            return true;
        }
    }

    internal class Program
    {
        static void Main(string[] args)
        {
            Console.OutputEncoding = Encoding.UTF8;
            Console.WriteLine("ЭВОЛЮЦИОННЫЙ ПОИСК ЛОГИЧЕСКИХ ЗАКОНОМЕРНОСТЕЙ (C# / .NET)");
            Console.WriteLine();
            RunAllExperiments();
            Console.WriteLine();
            Console.WriteLine("Работа программы успешно завершена. Нажмите Enter для выхода...");
            Console.ReadLine();
        }

        static void RunAllExperiments()
        {
            StringBuilder reportBuilder = new StringBuilder();
            reportBuilder.AppendLine("ЭВОЛЮЦИОННЫЙ ПОИСК ЛОГИЧЕСКИХ ЗАКОНОМЕРНОСТЕЙ (C# / .NET)");
            reportBuilder.AppendLine();

            Console.WriteLine();
            Console.WriteLine("Запуск полного вычислительного эксперимента (GA-RuleMiner, CART, RIPPER)");
            Console.WriteLine();

            Console.WriteLine("[ТЕСТ 1] Обработка датасета Iris (3 класса, 4 числовых признака, N=150)...");
            Tuple<double[][], int[], string[], string[]> irisData = File.Exists("iris.csv")
                ? LoadCsvDataset("iris.csv") : LoadIrisDataset();
            RunExperiment("Iris", irisData.Item1, irisData.Item2, irisData.Item3, irisData.Item4, reportBuilder);
            RunBaselineCartAndRipper("Iris", irisData.Item1, irisData.Item2, irisData.Item3, irisData.Item4, reportBuilder);

            if (File.Exists("wine.csv"))
            {
                Console.WriteLine();
                Console.WriteLine("[ТЕСТ CSV] Обработка wine.csv...");
                var wineData = LoadCsvDataset("wine.csv");
                RunExperiment("Wine", wineData.Item1, wineData.Item2, wineData.Item3, wineData.Item4, reportBuilder);
                RunBaselineCartAndRipper("Wine", wineData.Item1, wineData.Item2, wineData.Item3, wineData.Item4, reportBuilder);
            }
            if (File.Exists("breast_cancer.csv"))
            {
                Console.WriteLine();
                Console.WriteLine("[ТЕСТ CSV] Обработка breast_cancer.csv...");
                var cancerData = LoadCsvDataset("breast_cancer.csv");
                RunExperiment("Breast Cancer", cancerData.Item1, cancerData.Item2, cancerData.Item3, cancerData.Item4, reportBuilder);
                RunBaselineCartAndRipper("Breast Cancer", cancerData.Item1, cancerData.Item2, cancerData.Item3, cancerData.Item4, reportBuilder);
            }
            if (File.Exists("diabetes.csv"))
            {
                Console.WriteLine();
                Console.WriteLine("[ТЕСТ CSV] Обработка diabetes.csv...");
                var diabData = LoadCsvDataset("diabetes.csv");
                RunExperiment("Diabetes", diabData.Item1, diabData.Item2, diabData.Item3, diabData.Item4, reportBuilder);
                RunBaselineCartAndRipper("Diabetes", diabData.Item1, diabData.Item2, diabData.Item3, diabData.Item4, reportBuilder);
            }

            Console.WriteLine();
            Console.WriteLine("[ТЕСТ 2] Обработка Synthetic-Noise (1000 объектов, 15 признаков, 3 класса, шум 10%)...");
            Tuple<double[][], int[], string[], string[]> noiseData = GenerateSyntheticNoise(1000, 15, 0.10, seed: 123);
            RunExperiment("Synthetic-Noise", noiseData.Item1, noiseData.Item2, noiseData.Item3, noiseData.Item4, reportBuilder);
            RunBaselineCartAndRipper("Synthetic-Noise", noiseData.Item1, noiseData.Item2, noiseData.Item3, noiseData.Item4, reportBuilder);

            SaveReportToFile("results.txt", reportBuilder.ToString());
            Console.WriteLine();
            Console.WriteLine("[INFO] Итоговый отчет и извлеченные базы правил успешно сохранены в файл: results.txt");
            Console.WriteLine("Все вычислительные эксперименты успешно завершены.");
        }

        static void RunBaselineCartAndRipper(string name, double[][] x, int[] y, string[] featureNames, string[] classNames, StringBuilder reportBuilder)
        {
            int kFolds = 5;
            List<int>[] folds = CreateStratifiedFolds(y, kFolds, seed: 42);

            double cartAcc = 0.0, cartF1 = 0.0, cartRules = 0.0, cartLen = 0.0;
            double ripAcc = 0.0, ripF1 = 0.0, ripRules = 0.0, ripLen = 0.0;

            for (int f = 0; f < kFolds; f++)
            {
                List<int> testIdx = folds[f];
                List<int> trainIdx = Enumerable.Range(0, x.Length).Except(testIdx).ToList();
                double[][] trainX = trainIdx.Select(i => x[i]).ToArray();
                int[] trainY = trainIdx.Select(i => y[i]).ToArray();
                double[][] testX = testIdx.Select(i => x[i]).ToArray();
                int[] testY = testIdx.Select(i => y[i]).ToArray();

                CartRuleClassifier cart = new CartRuleClassifier();
                cart.Train(trainX, trainY);
                int[] cPreds = testX.Select(s => cart.Predict(s)).ToArray();
                int cOk = 0;
                for (int i = 0; i < testY.Length; i++) if (cPreds[i] == testY[i]) cOk++;
                cartAcc += (double)cOk / testY.Length;
                cartF1 += CalculateMacroF1(testY, cPreds, classNames.Length);
                cartRules += cart.ExtractedRules.Count;
                cartLen += cart.ExtractedRules.Count > 0 ? cart.ExtractedRules.Average(r => r.Conditions.Count) : 0.0;

                RipperRuleClassifier ripper = new RipperRuleClassifier();
                ripper.Train(trainX, trainY);
                int[] rPreds = testX.Select(s => ripper.Predict(s)).ToArray();
                int rOk = 0;
                for (int i = 0; i < testY.Length; i++) if (rPreds[i] == testY[i]) rOk++;
                ripAcc += (double)rOk / testY.Length;
                ripF1 += CalculateMacroF1(testY, rPreds, classNames.Length);
                ripRules += ripper.RuleSet.Count;
                ripLen += ripper.RuleSet.Count > 0 ? ripper.RuleSet.Average(r => r.Conditions.Count) : 0.0;
            }

            string lineCart = string.Format(CultureInfo.InvariantCulture,
                "  [CART]   Acc={0:F3}, MacroF1={1:F3}, Rules={2:F1}, AvgLen={3:F1}",
                cartAcc / kFolds, cartF1 / kFolds, cartRules / kFolds, cartLen / kFolds);
            string lineRipper = string.Format(CultureInfo.InvariantCulture,
                "  [RIPPER] Acc={0:F3}, MacroF1={1:F3}, Rules={2:F1}, AvgLen={3:F1}",
                ripAcc / kFolds, ripF1 / kFolds, ripRules / kFolds, ripLen / kFolds);

            Console.WriteLine();
            Console.WriteLine("Базовые алгоритмы (" + name + "):");
            Console.WriteLine(lineCart);
            Console.WriteLine(lineRipper);

            reportBuilder.AppendLine();
            reportBuilder.AppendLine("Базовые алгоритмы (" + name + "):");
            reportBuilder.AppendLine(lineCart);
            reportBuilder.AppendLine(lineRipper);
        }
        static void RunExperiment(string name, double[][] x, int[] y, string[] featureNames, string[] classNames, StringBuilder reportBuilder)
        {
            int nFeatures = x[0].Length;
            int kFolds = 5;
            List<int>[] folds = CreateStratifiedFolds(y, kFolds, seed: 42);
            double totalAcc = 0.0;
            double totalMacroF1 = 0.0;
            double totalRules = 0.0;
            double totalRuleLen = 0.0;
            double totalTrainTimeSec = 0.0;

            for (int f = 0; f < kFolds; f++)
            {
                List<int> testIndices = folds[f];
                List<int> trainIndices = Enumerable.Range(0, x.Length).Except(testIndices).ToList();
                double[][] trainX = trainIndices.Select(i => x[i]).ToArray();
                int[] trainY = trainIndices.Select(i => y[i]).ToArray();
                double[][] testX = testIndices.Select(i => x[i]).ToArray();
                int[] testY = testIndices.Select(i => y[i]).ToArray();

                // Диапазоны признаков вычисляются только по обучающей части текущего фолда.
                Tuple<double, double>[] foldRanges = new Tuple<double, double>[nFeatures];
                for (int j = 0; j < nFeatures; j++)
                {
                    int featureIndex = j;
                    foldRanges[j] = new Tuple<double, double>(
                        trainX.Min(row => row[featureIndex]),
                        trainX.Max(row => row[featureIndex]));
                }

                SequentialCoveringClassifier clf = new SequentialCoveringClassifier();
                Stopwatch sw = Stopwatch.StartNew();
                clf.Train(trainX, trainY, foldRanges, verbose: (f == 0));
                sw.Stop();
                totalTrainTimeSec += sw.Elapsed.TotalSeconds;

                int correct = 0;
                int[] preds = new int[testY.Length];
                for (int i = 0; i < testX.Length; i++)
                {
                    preds[i] = clf.Predict(testX[i]);
                    if (preds[i] == testY[i]) correct++;
                }

                double acc = (double)correct / testY.Length;
                double f1 = CalculateMacroF1(testY, preds, classNames.Length);
                totalAcc += acc;
                totalMacroF1 += f1;
                totalRules += clf.RuleBase.Count;
                totalRuleLen += clf.RuleBase.Count > 0
                    ? clf.RuleBase.Average(r => r.Genes.Count(g => g.IsActive)) : 0.0;
            }

            double avgAcc = totalAcc / kFolds;
            double avgMacroF1 = totalMacroF1 / kFolds;
            double avgRules = totalRules / kFolds;
            double avgRuleLen = totalRuleLen / kFolds;
            double avgTrainTimeSec = totalTrainTimeSec / kFolds;

            string resHeader = string.Format("Результаты кросс-валидации ({0}):", name);
            string resAcc = string.Format("Средняя точность (Accuracy)  : {0:F3}", avgAcc);
            string resF1 = string.Format("Сбалансированная F1 (Macro)   : {0:F3}", avgMacroF1);
            string resRules = string.Format("Среднее количество правил     : {0:F1}", avgRules);
            string resLen = string.Format("Средняя длина правила         : {0:F1}", avgRuleLen);
            string resTime = string.Format("Среднее время обучения, с     : {0:F3}", avgTrainTimeSec);

            Console.WriteLine();
            Console.WriteLine(resHeader);
            Console.WriteLine(resAcc);
            Console.WriteLine(resF1);
            Console.WriteLine(resRules);
            Console.WriteLine(resLen);
            Console.WriteLine(resTime);
            reportBuilder.AppendLine();
            reportBuilder.AppendLine(resHeader);
            reportBuilder.AppendLine(resAcc);
            reportBuilder.AppendLine(resF1);
            reportBuilder.AppendLine(resRules);
            reportBuilder.AppendLine(resLen);
            reportBuilder.AppendLine(resTime);

            // Отдельное обучение на полной выборке используется только для демонстрации правил.
            // Эти правила не участвуют в оценке качества кросс-валидации.
            Tuple<double, double>[] fullRanges = new Tuple<double, double>[nFeatures];
            for (int j = 0; j < nFeatures; j++)
            {
                int featureIndex = j;
                fullRanges[j] = new Tuple<double, double>(
                    x.Min(row => row[featureIndex]),
                    x.Max(row => row[featureIndex]));
            }
            SequentialCoveringClassifier fullDataClassifier = new SequentialCoveringClassifier();
            fullDataClassifier.Train(x, y, fullRanges, verbose: false);

            if (fullDataClassifier.RuleBase.Count > 0)
            {
                string kbHeader = string.Format("Примеры правил модели, обученной на полной выборке ({0}; не оценка CV):", name);
                Console.WriteLine();
                Console.WriteLine(kbHeader);
                reportBuilder.AppendLine();
                reportBuilder.AppendLine(kbHeader);
                int rNum = 1;
                foreach (RuleChromosome rule in fullDataClassifier.RuleBase)
                {
                    List<string> conditions = new List<string>();
                    for (int j = 0; j < rule.Genes.Count; j++)
                    {
                        if (rule.Genes[j].IsActive)
                            conditions.Add(string.Format("{0} in [{1:F2}, {2:F2}]", featureNames[j], rule.Genes[j].Low, rule.Genes[j].High));
                    }
                    string condStr = conditions.Count > 0 ? string.Join(" И ", conditions) : "ИСТИНА";
                    string ruleLine = string.Format("  Правило {0}: ЕСЛИ ({1}) ТО Класс = {2} (Conf={3:F2}, Rec={4:F2})",
                                                    rNum++, condStr, classNames[rule.TargetClass], rule.Precision, rule.Recall);
                    Console.WriteLine(ruleLine);
                    reportBuilder.AppendLine(ruleLine);
                }
                string defLine = string.Format("  Класс по умолчанию: {0}", classNames[fullDataClassifier.DefaultClass]);
                Console.WriteLine(defLine);
                reportBuilder.AppendLine(defLine);
            }
        }

        static double CalculateMacroF1(int[] actual, int[] predicted, int classCount)
        {
            double sumF1 = 0.0;
            for (int c = 0; c < classCount; c++)
            {
                int tp = 0, fp = 0, fn = 0;
                for (int i = 0; i < actual.Length; i++)
                {
                    if (predicted[i] == c && actual[i] == c) tp++;
                    else if (predicted[i] == c && actual[i] != c) fp++;
                    else if (predicted[i] != c && actual[i] == c) fn++;
                }
                double p = (tp + fp) > 0 ? (double)tp / (tp + fp) : 0.0;
                double r = (tp + fn) > 0 ? (double)tp / (tp + fn) : 0.0;
                double f1 = (p + r) > 0 ? 2.0 * p * r / (p + r) : 0.0;
                sumF1 += f1;
            }
            return sumF1 / classCount;
        }

        static List<int>[] CreateStratifiedFolds(int[] y, int kFolds, int seed)
        {
            Random rand = new Random(seed);
            List<int>[] folds = Enumerable.Range(0, kFolds).Select(_ => new List<int>()).ToArray();
            List<int> classes = y.Distinct().ToList();

            foreach (int c in classes)
            {
                List<int> indices = Enumerable.Range(0, y.Length).Where(i => y[i] == c).OrderBy(_ => rand.Next()).ToList();
                for (int i = 0; i < indices.Count; i++)
                {
                    folds[i % kFolds].Add(indices[i]);
                }
            }
            return folds;
        }

        static Tuple<double[][], int[], string[], string[]> LoadIrisDataset()
        {
            string[] featureNames = new string[] { "sepal_length", "sepal_width", "petal_length", "petal_width" };
            string[] classNames = new string[] { "Iris-setosa", "Iris-versicolor", "Iris-virginica" };

            double[][] rawX = new double[][]
            {
                // 50 экземпляров Iris-setosa (класс 0)
                new double[] { 5.1, 3.5, 1.4, 0.2 }, new double[] { 4.9, 3.0, 1.4, 0.2 }, new double[] { 4.7, 3.2, 1.3, 0.2 }, new double[] { 4.6, 3.1, 1.5, 0.2 },
                new double[] { 5.0, 3.6, 1.4, 0.2 }, new double[] { 5.4, 3.9, 1.7, 0.4 }, new double[] { 4.6, 3.4, 1.4, 0.3 }, new double[] { 5.0, 3.4, 1.5, 0.2 },
                new double[] { 4.4, 2.9, 1.4, 0.2 }, new double[] { 4.9, 3.1, 1.5, 0.1 }, new double[] { 5.4, 3.7, 1.5, 0.2 }, new double[] { 4.8, 3.4, 1.6, 0.2 },
                new double[] { 4.8, 3.0, 1.4, 0.1 }, new double[] { 4.3, 3.0, 1.1, 0.1 }, new double[] { 5.8, 4.0, 1.2, 0.2 }, new double[] { 5.7, 4.4, 1.5, 0.4 },
                new double[] { 5.4, 3.9, 1.3, 0.4 }, new double[] { 5.1, 3.5, 1.4, 0.3 }, new double[] { 5.7, 3.8, 1.7, 0.3 }, new double[] { 5.1, 3.8, 1.5, 0.3 },
                new double[] { 5.4, 3.4, 1.7, 0.2 }, new double[] { 5.1, 3.7, 1.5, 0.4 }, new double[] { 4.6, 3.6, 1.0, 0.2 }, new double[] { 5.1, 3.3, 1.7, 0.5 },
                new double[] { 4.8, 3.4, 1.9, 0.2 }, new double[] { 5.0, 3.0, 1.6, 0.2 }, new double[] { 5.0, 3.4, 1.6, 0.4 }, new double[] { 5.2, 3.5, 1.5, 0.2 },
                new double[] { 5.2, 3.4, 1.4, 0.2 }, new double[] { 4.7, 3.2, 1.6, 0.2 }, new double[] { 4.8, 3.1, 1.6, 0.2 }, new double[] { 5.4, 3.4, 1.5, 0.4 },
                new double[] { 5.2, 4.1, 1.5, 0.1 }, new double[] { 5.5, 4.2, 1.4, 0.2 }, new double[] { 4.9, 3.1, 1.5, 0.2 }, new double[] { 5.0, 3.2, 1.2, 0.2 },
                new double[] { 5.5, 3.5, 1.3, 0.2 }, new double[] { 4.9, 3.6, 1.4, 0.1 }, new double[] { 4.4, 3.0, 1.3, 0.2 }, new double[] { 5.1, 3.4, 1.5, 0.2 },
                new double[] { 5.0, 3.5, 1.3, 0.3 }, new double[] { 4.5, 2.3, 1.3, 0.3 }, new double[] { 4.4, 3.2, 1.3, 0.2 }, new double[] { 5.0, 3.5, 1.6, 0.6 },
                new double[] { 5.1, 3.8, 1.9, 0.4 }, new double[] { 4.8, 3.0, 1.4, 0.3 }, new double[] { 5.1, 3.8, 1.6, 0.2 }, new double[] { 4.6, 3.2, 1.4, 0.2 },
                new double[] { 5.3, 3.7, 1.5, 0.2 }, new double[] { 5.0, 3.3, 1.4, 0.2 },
                // 50 экземпляров Iris-versicolor (класс 1)
                new double[] { 7.0, 3.2, 4.7, 1.4 }, new double[] { 6.4, 3.2, 4.5, 1.5 }, new double[] { 6.9, 3.1, 4.9, 1.5 }, new double[] { 5.5, 2.3, 4.0, 1.3 },
                new double[] { 6.5, 2.8, 4.6, 1.5 }, new double[] { 5.7, 2.8, 4.5, 1.3 }, new double[] { 6.3, 3.3, 4.7, 1.6 }, new double[] { 4.9, 2.4, 3.3, 1.0 },
                new double[] { 6.6, 2.9, 4.6, 1.3 }, new double[] { 5.2, 2.7, 3.9, 1.4 }, new double[] { 5.0, 2.0, 3.5, 1.0 }, new double[] { 5.9, 3.0, 4.2, 1.5 },
                new double[] { 6.0, 2.2, 4.0, 1.0 }, new double[] { 6.1, 2.9, 4.7, 1.4 }, new double[] { 5.6, 2.9, 3.6, 1.3 }, new double[] { 6.7, 3.1, 4.4, 1.4 },
                new double[] { 5.6, 3.0, 4.5, 1.5 }, new double[] { 5.8, 2.7, 4.1, 1.0 }, new double[] { 6.2, 2.2, 4.5, 1.5 }, new double[] { 5.6, 2.5, 3.9, 1.1 },
                new double[] { 5.9, 3.2, 4.8, 1.8 }, new double[] { 6.1, 2.8, 4.0, 1.3 }, new double[] { 6.3, 2.5, 4.9, 1.5 }, new double[] { 6.1, 2.8, 4.7, 1.2 },
                new double[] { 6.4, 2.9, 4.3, 1.3 }, new double[] { 6.6, 3.0, 4.4, 1.4 }, new double[] { 6.8, 2.8, 4.8, 1.4 }, new double[] { 6.7, 3.0, 5.0, 1.7 },
                new double[] { 6.0, 2.9, 4.5, 1.5 }, new double[] { 5.7, 2.6, 3.5, 1.0 }, new double[] { 5.5, 2.4, 3.8, 1.1 }, new double[] { 5.5, 2.4, 3.7, 1.0 },
                new double[] { 5.8, 2.7, 3.9, 1.2 }, new double[] { 6.0, 2.7, 5.1, 1.6 }, new double[] { 5.4, 3.0, 4.5, 1.5 }, new double[] { 6.0, 3.4, 4.5, 1.6 },
                new double[] { 6.7, 3.1, 4.7, 1.5 }, new double[] { 6.3, 2.3, 4.4, 1.3 }, new double[] { 5.6, 3.0, 4.1, 1.3 }, new double[] { 5.5, 2.5, 4.0, 1.3 },
                new double[] { 5.5, 2.6, 4.4, 1.2 }, new double[] { 6.1, 3.0, 4.6, 1.4 }, new double[] { 5.8, 2.6, 4.0, 1.2 }, new double[] { 5.0, 2.3, 3.3, 1.0 },
                new double[] { 5.6, 2.7, 4.2, 1.3 }, new double[] { 5.7, 3.0, 4.2, 1.2 }, new double[] { 5.7, 2.9, 4.2, 1.3 }, new double[] { 6.2, 2.9, 4.3, 1.3 },
                new double[] { 5.1, 2.5, 3.0, 1.1 }, new double[] { 5.7, 2.8, 4.1, 1.3 },
                // 50 экземпляров Iris-virginica (класс 2)
                new double[] { 6.3, 3.3, 6.0, 2.5 }, new double[] { 5.8, 2.7, 5.1, 1.9 }, new double[] { 7.1, 3.0, 5.9, 2.1 }, new double[] { 6.3, 2.9, 5.6, 1.8 },
                new double[] { 6.5, 3.0, 5.8, 2.2 }, new double[] { 7.6, 3.0, 6.6, 2.1 }, new double[] { 4.9, 2.5, 4.5, 1.7 }, new double[] { 7.3, 2.9, 6.3, 1.8 },
                new double[] { 6.7, 2.5, 5.8, 1.8 }, new double[] { 7.2, 3.6, 6.1, 2.5 }, new double[] { 6.5, 3.2, 5.1, 2.0 }, new double[] { 6.4, 2.7, 5.3, 1.9 },
                new double[] { 6.8, 3.0, 5.5, 2.1 }, new double[] { 5.7, 2.5, 5.0, 2.0 }, new double[] { 5.8, 2.8, 5.1, 2.4 }, new double[] { 6.4, 3.2, 5.3, 2.3 },
                new double[] { 6.5, 3.0, 5.5, 1.8 }, new double[] { 7.7, 3.8, 6.7, 2.2 }, new double[] { 7.7, 2.6, 6.9, 2.3 }, new double[] { 6.0, 2.2, 5.0, 1.5 },
                new double[] { 6.9, 3.2, 5.7, 2.3 }, new double[] { 5.6, 2.8, 4.9, 2.0 }, new double[] { 7.7, 2.8, 6.7, 2.0 }, new double[] { 6.3, 2.7, 4.9, 1.8 },
                new double[] { 6.7, 3.3, 5.7, 2.1 }, new double[] { 7.2, 3.2, 6.0, 1.8 }, new double[] { 6.2, 2.8, 4.8, 1.8 }, new double[] { 6.1, 3.0, 4.9, 1.8 },
                new double[] { 6.4, 2.8, 5.6, 2.1 }, new double[] { 7.2, 3.0, 5.8, 1.6 }, new double[] { 7.4, 2.8, 6.1, 1.9 }, new double[] { 7.9, 3.8, 6.4, 2.0 },
                new double[] { 6.4, 2.8, 5.6, 2.2 }, new double[] { 6.3, 2.8, 5.1, 1.5 }, new double[] { 6.1, 2.6, 5.6, 1.4 }, new double[] { 7.7, 3.0, 6.1, 2.3 },
                new double[] { 6.3, 3.4, 5.6, 2.4 }, new double[] { 6.4, 3.1, 5.5, 1.8 }, new double[] { 6.0, 3.0, 4.8, 1.8 }, new double[] { 6.9, 3.1, 5.4, 2.1 },
                new double[] { 6.7, 3.1, 5.6, 2.4 }, new double[] { 6.9, 3.1, 5.1, 2.3 }, new double[] { 5.8, 2.7, 5.1, 1.9 }, new double[] { 6.8, 3.2, 5.9, 2.3 },
                new double[] { 6.7, 3.3, 5.7, 2.5 }, new double[] { 6.7, 3.0, 5.2, 2.3 }, new double[] { 6.3, 2.5, 5.0, 1.9 }, new double[] { 6.5, 3.0, 5.2, 2.0 },
                new double[] { 6.2, 3.4, 5.4, 2.3 }, new double[] { 5.9, 3.0, 5.1, 1.8 }
            };

            int[] y = new int[150];
            for (int i = 0; i < 50; i++) y[i] = 0;
            for (int i = 50; i < 100; i++) y[i] = 1;
            for (int i = 100; i < 150; i++) y[i] = 2;

            return new Tuple<double[][], int[], string[], string[]>(rawX, y, featureNames, classNames);
        }

        private static Tuple<double[][], int[], string[], string[]> LoadCsvDataset(string filePath)
        {
            if (!File.Exists(filePath))
                throw new FileNotFoundException("CSV-файл не найден.", filePath);

            List<string[]> rows = File.ReadAllLines(filePath)
                .Where(line => !string.IsNullOrWhiteSpace(line))
                .Select(ParseCsvLine)
                .ToList();

            if (rows.Count == 0 || rows[0].Length < 2)
                throw new InvalidDataException(
                    "CSV-файл должен содержать хотя бы один признак и столбец класса.");

            int columnCount = rows[0].Length;
            int featureCount = columnCount - 1;
            bool hasHeader = false;

            for (int i = 0; i < featureCount; i++)
            {
                double value;
                if (!TryParseDouble(rows[0][i], out value))
                {
                    hasHeader = true;
                    break;
                }
            }

            int firstDataRow = hasHeader ? 1 : 0;
            if (firstDataRow >= rows.Count)
                throw new InvalidDataException("В CSV-файле нет строк с данными.");

            string[] featureNames = hasHeader
                ? rows[0].Take(featureCount).ToArray()
                : Enumerable.Range(1, featureCount)
                    .Select(i => "feature_" + i)
                    .ToArray();

            List<double[]> features = new List<double[]>();
            List<string> labels = new List<string>();

            for (int rowIndex = firstDataRow; rowIndex < rows.Count; rowIndex++)
            {
                string[] row = rows[rowIndex];

                if (row.Length != columnCount)
                {
                    throw new InvalidDataException(
                        string.Format(
                            CultureInfo.InvariantCulture,
                            "В строке {0} найдено {1} столбцов вместо {2}.",
                            rowIndex + 1,
                            row.Length,
                            columnCount));
                }

                double[] featureRow = new double[featureCount];

                for (int i = 0; i < featureCount; i++)
                {
                    if (!TryParseDouble(row[i], out featureRow[i]))
                    {
                        throw new InvalidDataException(
                            string.Format(
                                CultureInfo.InvariantCulture,
                                "Некорректное числовое значение '{0}' в строке {1}.",
                                row[i],
                                rowIndex + 1));
                    }
                }

                features.Add(featureRow);
                labels.Add(row[featureCount].Trim());
            }

            string[] classNames = labels.Distinct().ToArray();
            int[] y = labels
                .Select(label => Array.IndexOf(classNames, label))
                .ToArray();

            return new Tuple<double[][], int[], string[], string[]>
            (
                features.ToArray(),
                y,
                featureNames,
                classNames
            );
        }

        private static string[] ParseCsvLine(string line)
        {
            List<string> fields = new List<string>();
            StringBuilder field = new StringBuilder();
            bool insideQuotes = false;

            for (int i = 0; i < line.Length; i++)
            {
                char current = line[i];

                if (current == '"')
                {
                    if (insideQuotes && i + 1 < line.Length && line[i + 1] == '"')
                    {
                        field.Append('"');
                        i++;
                    }
                    else
                    {
                        insideQuotes = !insideQuotes;
                    }
                }
                else if (current == ',' && !insideQuotes)
                {
                    fields.Add(field.ToString().Trim());
                    field.Clear();
                }
                else
                {
                    field.Append(current);
                }
            }

            if (insideQuotes)
                throw new InvalidDataException("В CSV-файле обнаружены незакрытые кавычки.");

            fields.Add(field.ToString().Trim());
            return fields.ToArray();
        }

        private static bool TryParseDouble(string value, out double result)
        {
            return double.TryParse(
                       value.Trim(),
                       NumberStyles.Float | NumberStyles.AllowThousands,
                       CultureInfo.InvariantCulture,
                       out result)
                   || double.TryParse(
                       value.Trim(),
                       NumberStyles.Float | NumberStyles.AllowThousands,
                       CultureInfo.CurrentCulture,
                       out result);
        }

        private static void SaveReportToFile(string filePath, string report)
        {
            File.WriteAllText(filePath, report, Encoding.UTF8);
        }

        private static Tuple<double[][], int[], string[], string[]> GenerateSyntheticNoise(
            int nSamples,
            int nFeatures,
            double noiseRate,
            int seed = 42)
        {
            if (nSamples <= 0)
                throw new ArgumentOutOfRangeException(nameof(nSamples));

            if (nFeatures < 3)
                throw new ArgumentOutOfRangeException(nameof(nFeatures));

            if (noiseRate < 0.0 || noiseRate > 1.0)
                throw new ArgumentOutOfRangeException(nameof(noiseRate));

            Random random = new Random(seed);
            string[] featureNames = Enumerable.Range(1, nFeatures)
                .Select(i => "feature_" + i)
                .ToArray();
            string[] classNames = { "Class0", "Class1", "Class2" };

            double[][] x = new double[nSamples][];
            int[] y = new int[nSamples];

            for (int i = 0; i < nSamples; i++)
            {
                int classLabel = i % classNames.Length;
                y[i] = classLabel;
                x[i] = new double[nFeatures];

                for (int j = 0; j < nFeatures; j++)
                {
                    x[i][j] = j < 3
                        ? classLabel * 3.0 + random.NextDouble() * 2.0
                        : random.NextDouble() * 10.0;
                }
            }

            int noisyCount = (int)(nSamples * noiseRate);
            foreach (int index in Enumerable.Range(0, nSamples)
                         .OrderBy(_ => random.Next())
                         .Take(noisyCount))
            {
                y[index] = (y[index] + random.Next(1, classNames.Length)) % classNames.Length;
            }

            return new Tuple<double[][], int[], string[], string[]>(
                x,
                y,
                featureNames,
                classNames);
        }
    }
}
public class DecisionRule
{
    public int TargetClass { get; set; }
    public List<Tuple<int, double, double>> Conditions { get; set; }
    public double Precision { get; set; }
    public int CoverageCount { get; set; }

    public DecisionRule(int targetClass)
    {
        TargetClass = targetClass;
        Conditions = new List<Tuple<int, double, double>>();
        Precision = 0.0;
        CoverageCount = 0;
    }

    public DecisionRule Clone()
    {
        DecisionRule copy = new DecisionRule(TargetClass);
        copy.Precision = Precision;
        copy.CoverageCount = CoverageCount;
        foreach (var c in Conditions)
            copy.Conditions.Add(new Tuple<int, double, double>(c.Item1, c.Item2, c.Item3));
        return copy;
    }

    public bool Matches(double[] sample)
    {
        for (int i = 0; i < Conditions.Count; i++)
        {
            int feat = Conditions[i].Item1;
            double low = Conditions[i].Item2;
            double high = Conditions[i].Item3;
            if (sample[feat] < low || sample[feat] > high)
                return false;
        }
        return true;
    }
}

public class CartTreeNode
{
    public bool IsLeaf { get; set; }
    public int PredictedClass { get; set; }
    public int FeatureIndex { get; set; }
    public double Threshold { get; set; }
    public CartTreeNode Left { get; set; }
    public CartTreeNode Right { get; set; }
    public List<Tuple<int, double, double>> PathConditions { get; set; }

    public CartTreeNode()
    {
        PathConditions = new List<Tuple<int, double, double>>();
    }
}

public class CartRuleClassifier
{
    private readonly int _maxDepth;
    private readonly int _minSamplesSplit;
    private CartTreeNode _root;
    private int _defaultClass;
    public List<DecisionRule> ExtractedRules { get; private set; }

    public CartRuleClassifier(int maxDepth = 5, int minSamplesSplit = 6)
    {
        _maxDepth = maxDepth;
        _minSamplesSplit = minSamplesSplit;
        ExtractedRules = new List<DecisionRule>();
    }

    public void Train(double[][] x, int[] y)
    {
        ExtractedRules.Clear();
        if (x == null || x.Length == 0) return;

        _defaultClass = y.GroupBy(c => c)
                         .OrderByDescending(g => g.Count())
                         .ThenBy(g => g.Key)
                         .First().Key;

        int[] allIndices = Enumerable.Range(0, x.Length).ToArray();
        List<Tuple<int, double, double>> emptyConds = new List<Tuple<int, double, double>>();
        _root = BuildNode(x, y, allIndices, 0, emptyConds);
        CollectLeafRules(_root, x, y);
    }

    private CartTreeNode BuildNode(double[][] x, int[] y, int[] indices, int depth,
                                   List<Tuple<int, double, double>> currentConds)
    {
        CartTreeNode node = new CartTreeNode();
        node.PathConditions = currentConds.Select(c => new Tuple<int, double, double>(c.Item1, c.Item2, c.Item3)).ToList();

        int majorityClass = indices.GroupBy(i => y[i])
                                   .OrderByDescending(g => g.Count())
                                   .ThenBy(g => g.Key)
                                   .First().Key;
        node.PredictedClass = majorityClass;

        double currentGini = ComputeGini(y, indices);
        if (depth >= _maxDepth || indices.Length < _minSamplesSplit || currentGini <= 1e-9)
        {
            node.IsLeaf = true;
            return node;
        }

        int nFeatures = x[0].Length;
        double bestGain = 0.0;
        int bestFeat = -1;
        double bestThresh = 0.0;
        int[] bestLeft = null;
        int[] bestRight = null;

        for (int j = 0; j < nFeatures; j++)
        {
            double[] sortedVals = indices.Select(i => x[i][j]).Distinct().OrderBy(v => v).ToArray();
            if (sortedVals.Length < 2) continue;

            for (int s = 0; s < sortedVals.Length - 1; s++)
            {
                double thresh = 0.5 * (sortedVals[s] + sortedVals[s + 1]);
                List<int> leftList = new List<int>();
                List<int> rightList = new List<int>();

                for (int k = 0; k < indices.Length; k++)
                {
                    int idx = indices[k];
                    if (x[idx][j] <= thresh) leftList.Add(idx);
                    else rightList.Add(idx);
                }

                if (leftList.Count == 0 || rightList.Count == 0) continue;

                double pLeft = (double)leftList.Count / indices.Length;
                double pRight = (double)rightList.Count / indices.Length;
                double weightedGini = pLeft * ComputeGini(y, leftList.ToArray()) +
                                      pRight * ComputeGini(y, rightList.ToArray());
                double gain = currentGini - weightedGini;

                if (gain > bestGain)
                {
                    bestGain = gain;
                    bestFeat = j;
                    bestThresh = thresh;
                    bestLeft = leftList.ToArray();
                    bestRight = rightList.ToArray();
                }
            }
        }

        if (bestFeat < 0 || bestGain <= 1e-7)
        {
            node.IsLeaf = true;
            return node;
        }

        node.IsLeaf = false;
        node.FeatureIndex = bestFeat;
        node.Threshold = bestThresh;

        List<Tuple<int, double, double>> leftConds = currentConds
            .Select(c => new Tuple<int, double, double>(c.Item1, c.Item2, c.Item3)).ToList();
        leftConds.Add(new Tuple<int, double, double>(bestFeat, double.NegativeInfinity, bestThresh));

        List<Tuple<int, double, double>> rightConds = currentConds
            .Select(c => new Tuple<int, double, double>(c.Item1, c.Item2, c.Item3)).ToList();
        rightConds.Add(new Tuple<int, double, double>(bestFeat, bestThresh + double.Epsilon, double.PositiveInfinity));

        node.Left = BuildNode(x, y, bestLeft, depth + 1, leftConds);
        node.Right = BuildNode(x, y, bestRight, depth + 1, rightConds);
        return node;
    }

    private void CollectLeafRules(CartTreeNode node, double[][] x, int[] y)
    {
        if (node == null) return;
        if (node.IsLeaf)
        {
            DecisionRule rule = new DecisionRule(node.PredictedClass);
            rule.Conditions = node.PathConditions
                .Select(c => new Tuple<int, double, double>(c.Item1, c.Item2, c.Item3)).ToList();

            int tp = 0;
            int covered = 0;
            for (int i = 0; i < x.Length; i++)
            {
                if (rule.Matches(x[i]))
                {
                    covered++;
                    if (y[i] == rule.TargetClass) tp++;
                }
            }
            rule.CoverageCount = covered;
            rule.Precision = covered > 0 ? (double)tp / covered : 0.0;
            ExtractedRules.Add(rule);
            return;
        }
        CollectLeafRules(node.Left, x, y);
        CollectLeafRules(node.Right, x, y);
    }

    public int Predict(double[] sample)
    {
        if (_root == null) return _defaultClass;
        CartTreeNode cur = _root;
        while (!cur.IsLeaf)
        {
            if (sample[cur.FeatureIndex] <= cur.Threshold)
                cur = cur.Left;
            else
                cur = cur.Right;
        }
        return cur.PredictedClass;
    }

    private static double ComputeGini(int[] y, int[] indices)
    {
        if (indices.Length == 0) return 0.0;
        var counts = indices.GroupBy(i => y[i]).Select(g => g.Count()).ToList();
        double sumSq = 0.0;
        for (int i = 0; i < counts.Count; i++)
        {
            double p = (double)counts[i] / indices.Length;
            sumSq += p * p;
        }
        return 1.0 - sumSq;
    }
}

public class RipperRuleClassifier
{
    private readonly double _minPrecision;
    private readonly int _maxRulesPerClass;
    private readonly int _maxConditionsPerRule;
    private int _defaultClass;
    public List<DecisionRule> RuleSet { get; private set; }

    public RipperRuleClassifier(double minPrecision = 0.75, int maxRulesPerClass = 6, int maxConditionsPerRule = 4)
    {
        _minPrecision = minPrecision;
        _maxRulesPerClass = maxRulesPerClass;
        _maxConditionsPerRule = maxConditionsPerRule;
        RuleSet = new List<DecisionRule>();
    }

    public void Train(double[][] x, int[] y)
    {
        RuleSet.Clear();
        if (x == null || x.Length == 0) return;

        _defaultClass = y.GroupBy(c => c)
                         .OrderByDescending(g => g.Count())
                         .ThenBy(g => g.Key)
                         .First().Key;

        List<int> classes = y.Distinct().OrderBy(c => c).ToList();
        foreach (int targetClass in classes)
        {
            List<int> activePool = Enumerable.Range(0, x.Length).ToList();
            int addedForClass = 0;

            while (addedForClass < _maxRulesPerClass)
            {
                int posLeft = activePool.Count(i => y[i] == targetClass);
                if (posLeft < 3) break;

                DecisionRule rule = GrowAndPruneRule(x, y, activePool, targetClass);
                if (rule == null || rule.Conditions.Count == 0 || rule.Precision < _minPrecision || rule.CoverageCount == 0)
                    break;

                RuleSet.Add(rule);
                addedForClass++;

                List<int> remainingPool = new List<int>();
                for (int k = 0; k < activePool.Count; k++)
                {
                    int idx = activePool[k];
                    if (rule.Matches(x[idx]) && y[idx] == targetClass)
                        continue;
                    remainingPool.Add(idx);
                }
                activePool = remainingPool;
            }
        }
    }

    private DecisionRule GrowAndPruneRule(double[][] x, int[] y, List<int> pool, int targetClass)
    {
        DecisionRule rule = new DecisionRule(targetClass);
        int nFeatures = x[0].Length;

        for (int step = 0; step < _maxConditionsPerRule; step++)
        {
            List<int> matchedPool = pool.Where(idx => rule.Matches(x[idx])).ToList();
            int tpCur = matchedPool.Count(idx => y[idx] == targetClass);
            int fpCur = matchedPool.Count - tpCur;
            if (tpCur == 0) break;

            double bestScore = -1.0;
            Tuple<int, double, double> bestCond = null;

            for (int j = 0; j < nFeatures; j++)
            {
                double[] vals = matchedPool.Select(idx => x[idx][j]).Distinct().OrderBy(v => v).ToArray();
                if (vals.Length < 2) continue;

                for (int s = 0; s < vals.Length - 1; s++)
                {
                    double mid = 0.5 * (vals[s] + vals[s + 1]);

                    // Candidate 1: feature <= mid
                    var candLe = new Tuple<int, double, double>(j, double.NegativeInfinity, mid);
                    EvaluateCandidate(x, y, matchedPool, targetClass, candLe, ref bestScore, ref bestCond);

                    // Candidate 2: feature >= nextVal
                    double nextVal = vals[s + 1];
                    var candGe = new Tuple<int, double, double>(j, nextVal, double.PositiveInfinity);
                    EvaluateCandidate(x, y, matchedPool, targetClass, candGe, ref bestScore, ref bestCond);
                }
            }

            if (bestCond == null) break;

            rule.Conditions.Add(bestCond);
            UpdateRuleStats(rule, x, y);
            if (rule.Precision >= 0.9999 && fpCur == 0) break;
        }

        // Reduced-error / MDL-style pruning from the tail of conditions
        while (rule.Conditions.Count > 1)
        {
            UpdateRuleStats(rule, x, y);
            double fullScore = rule.Precision * Math.Log(rule.CoverageCount + 1.0);

            DecisionRule trimmed = rule.Clone();
            trimmed.Conditions.RemoveAt(trimmed.Conditions.Count - 1);
            UpdateRuleStats(trimmed, x, y);
            double trimmedScore = trimmed.Precision * Math.Log(trimmed.CoverageCount + 1.0);

            if (trimmedScore >= fullScore - 0.02)
            {
                rule = trimmed;
            }
            else
            {
                break;
            }
        }

        UpdateRuleStats(rule, x, y);
        return rule;
    }

    private static void EvaluateCandidate(double[][] x, int[] y, List<int> matchedPool, int targetClass,
                                          Tuple<int, double, double> cond, ref double bestScore,
                                          ref Tuple<int, double, double> bestCond)
    {
        int tp = 0;
        int fp = 0;
        int feat = cond.Item1;
        double low = cond.Item2;
        double high = cond.Item3;

        for (int k = 0; k < matchedPool.Count; k++)
        {
            int idx = matchedPool[k];
            double val = x[idx][feat];
            if (val >= low && val <= high)
            {
                if (y[idx] == targetClass) tp++;
                else fp++;
            }
        }

        if (tp == 0) return;
        double prec = (double)tp / (tp + fp);
        double gain = prec * ((double)tp / Math.Max(1, matchedPool.Count));
        if (gain > bestScore)
        {
            bestScore = gain;
            bestCond = cond;
        }
    }

    private static void UpdateRuleStats(DecisionRule rule, double[][] x, int[] y)
    {
        int tp = 0;
        int cov = 0;
        for (int i = 0; i < x.Length; i++)
        {
            if (rule.Matches(x[i]))
            {
                cov++;
                if (y[i] == rule.TargetClass) tp++;
            }
        }
        rule.CoverageCount = cov;
        rule.Precision = cov > 0 ? (double)tp / cov : 0.0;
    }

    public int Predict(double[] sample)
    {
        List<DecisionRule> hits = RuleSet.Where(r => r.Matches(sample)).ToList();
        if (hits.Count == 0) return _defaultClass;
        return hits.OrderByDescending(r => r.Precision)
                   .ThenByDescending(r => r.CoverageCount)
                   .First().TargetClass;
    }
}

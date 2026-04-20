# State of the art for the three systematic strategies

This document lists the academic and practitioner references that inform each of the three strategies. Every reference in the list is a real published work. Full journal or working paper metadata is provided so the reader can verify each citation.

## Strategy one. Taylor rule residual rates carry

The central idea is that the deviation of the observed policy rate from a Taylor rule benchmark carries information for the direction of future policy actions. A cross section of emerging market policy rates monetises this deviation through a carry strategy on short rates.

**Core references.**

Molodtsova, T. and Papell, D. H. (2009). "Out of sample exchange rate predictability with Taylor rule fundamentals". Journal of International Economics 77(2): 167 to 180. The authors document that Taylor rule fundamentals have out of sample predictive power for exchange rates at monthly frequency across twelve OECD economies.

Engel, C. and West, K. D. (2006). "Taylor rules and the Deutschmark dollar real exchange rate". Journal of Money, Credit and Banking 38(5): 1175 to 1194. The paper gives a present value rationalisation of the predictive power of Taylor rule fundamentals.

Clarida, R., Galí, J. and Gertler, M. (2000). "Monetary policy rules and macroeconomic stability: evidence and some theory". Quarterly Journal of Economics 115(1): 147 to 180. Reference estimation of Taylor rules across the main economies.

Orphanides, A. (2001). "Monetary policy rules based on real time data". American Economic Review 91(4): 964 to 985. Emphasises that real time data materially change the inferred rule.

Bauer, M. D. and Swanson, E. T. (2023). "An alternative explanation for the FED information effect". American Economic Review 113(3): 664 to 700. Shows that a portion of the response of long rates to policy announcements is driven by information rather than by pure monetary shocks, which is relevant when interpreting residual based signals.

Ferraro, D., Rogoff, K. and Rossi, B. (2015). "Can oil prices forecast exchange rates? An empirical analysis of the relationship between commodity prices and exchange rates". Journal of International Money and Finance 54: 116 to 141. Confirms the role of commodity prices in rate and FX forecasting.

**Empirical practice.**

Deutsche Bank and Goldman Sachs have documented implementations of Taylor rule based rates strategies on G10 and emerging market panels in their quantitative strategy research between 2015 and 2020. The academic backbone of those notes remains the Molodtsova and Papell framework.

## Strategy two. Oil conditional real exchange rate overlay

The central idea is that a commodity exporter with a credible rule has an equilibrium real exchange rate that depends on the oil price and the domestic policy rate. When the observed real exchange rate departs from this equilibrium, the economic forces that restore equilibrium produce a predictable direction for the currency.

**Core references.**

Frankel, J. A. (2010). "Monetary policy in emerging markets: a survey". NBER Working Paper 16125. Also published as chapter 25 in B. M. Friedman and M. Woodford, editors, Handbook of Monetary Economics volume 3B, Elsevier. The chapter advocates that commodity exporting central banks react to the commodity price.

Aghion, P., Bacchetta, P., Rancière, R. and Rogoff, K. (2009). "Exchange rate volatility and productivity growth: the role of financial development". Journal of Monetary Economics 56(4): 494 to 513. The paper motivates the inclusion of the real exchange rate in a Taylor rule for emerging economies.

Ball, L. (1999). "Policy rules for open economies". In J. B. Taylor, editor, Monetary Policy Rules, pages 127 to 144. University of Chicago Press. Proposes a small open economy version of the Taylor rule with weight on the nominal exchange rate.

Kilian, L. and Zhou, X. (2022). "Oil prices, exchange rates and interest rates". Journal of International Money and Finance 126: article 102679. Provides an updated econometric reading of the link between oil, FX and rates with an appropriate volatility control.

Chen, Y. C., Rogoff, K. S. and Rossi, B. (2010). "Can exchange rates forecast commodity prices?". Quarterly Journal of Economics 125(3): 1145 to 1194. Shows the dual direction of predictability between FX and commodity prices.

**Empirical practice.**

Commodity linked currencies like the ruble, the Norwegian krone and the Colombian peso are frequently traded against oil benchmarks in practitioner research. The academic papers listed above underpin this style of overlay.

## Strategy three. Regime switching rates volatility overlay

The central idea is that the nature of the monetary rule itself changes when the framework changes. The transition from an exchange rate target to an inflation target in Russia is a textbook example. A rolling structural break test on the Taylor rule maps into a regime flag, which in turn feeds a volatility overlay.

**Core references.**

Andrews, D. W. K. and Fair, R. C. (1988). "Inference in nonlinear econometric models with structural change". Review of Economic Studies 55(4): 615 to 639. The source of the Wald and LR type statistics used in the regime detection.

Hall, A. R. and Sen, A. (1999). "Structural stability testing in models estimated by generalized method of moments". Journal of Business and Economic Statistics 17(3): 335 to 348. The source of the O statistic that tests the stability of the over identifying restrictions.

Jawadi, F., Mallick, S. K. and Sousa, R. M. (2011). "Monetary policy rules in the BRICS: how important is nonlinearity?". NIPE Working Paper 18 of 2011, University of Minho. The paper documents smooth transition behaviour of monetary policy in the BRICS countries.

Nakamura, E. and Steinsson, J. (2018). "High frequency identification of monetary non neutrality: the information effect". Quarterly Journal of Economics 133(3): 1283 to 1330. The reference for the information content of monetary policy surprises.

Gürkaynak, R. S., Sack, B. and Swanson, E. T. (2005). "Do actions speak louder than words? The response of asset prices to monetary policy actions and statements". International Journal of Central Banking 1(1): 55 to 93. Methodological anchor for high frequency identification of monetary surprises.

Hamilton, J. D. (1989). "A new approach to the economic analysis of nonstationary time series and the business cycle". Econometrica 57(2): 357 to 384. The foundational regime switching model for macroeconomic data.

**Empirical practice.**

Rates volatility desks at major dealers regularly use regime filters inspired by this literature to calibrate a short gamma or long gamma stance. The Andrews and Fair statistic is a natural trigger here because it is attached to the same rule that is being estimated in the rest of the project.

## A note on robustness

Every reference in this document treats its statistical apparatus with care. A shared warning in the literature is that small sample inference in GMM with HAC covariance is fragile. The three strategies take this warning seriously. They use long rolling windows, conservative thresholds, and transaction cost assumptions that reflect live trading realities. Users who wish to deploy any of these strategies for research or production must validate the parameters on their own data and on their own execution environment.

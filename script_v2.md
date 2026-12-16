Talk script for slides/v2/main_icsds.tex. Item k is page k+1 of the PDF.

0. Hi everybody. Today I want to talk about a method for operator learning, and about how we can use it for uncertainty quantification.

1. What do we want to learn? The conditional expectation operator. It takes as input a function f of y, and outputs a function of x: the conditional expectation of f(Y) given X = x. One operator, the same object for every f. As in the standard supervised learning setting, we don't know the joint distribution of X and Y; we only observe a finite sample of pairs. So the main question is: how can we learn E from the sample?

2. Why do we want it? Because knowing E means knowing the whole conditional law of Y given X = x. With an indicator of y ≤ t, we get the conditional CDF. From the CDF we read prediction sets: intervals and HPD sets. And with f equal to y and y², we get the conditional mean and variance; with other indicators, tail probabilities. One operator answers every query, with no refitting.

3. How do we learn it? If E is compact, it has a singular value decomposition, just as a matrix does. On the left is the SVD of a matrix: a sum of rank-one pieces, built from orthonormal vectors and weighted by singular values. On the right, the same thing for E, with orthonormal functions of x and of y. The first term is the constant, with singular value one. And as for matrices, keeping the leading k terms gives the best rank-k approximation. So, to learn E, we learn its leading singular values and functions.

4. E has a simpler representation through a kernel. Writing the conditional expectation as an integral, the density ratio between the joint law and the product of the marginals appears: this is kappa. So E is an integral operator with kernel kappa. And kappa inherits the SVD of E: one plus the sum of singular values times products of the singular functions. Learning kappa is enough to learn E.

5. We define a low-rank model for kappa, its truncated SVD: one plus phi(x) transpose psi(y), where phi and psi take values in R^k. What we want is the model closest to the unknown kappa, in squared L2 distance. This looks hard, because we don't know kappa, but up to a constant this distance equals the loss L at the bottom, and L only involves expectations of our model, which we can estimate from data.

6. To minimise L, we borrow the idea of gradient boosting. Boosting minimises a risk, for example the squared error, by functional gradient descent: each step moves the function against the gradient, and each step is fitted by a tree. We do the same with our loss: with psi fixed, we take a gradient step in the function phi, and then the same for psi with phi fixed.

7. The functional gradient of L has a simple form: two times Sigma_psi times phi, minus two times m_psi. Sigma_psi is the second-moment matrix of psi(Y), and m_psi(x) is a conditional expectation: the expected value of psi(Y), centred, given X = x. The gradient for psi is the same after exchanging X and Y.

8. How do we compute this in practice? Every population quantity has a direct empirical counterpart. Expectations become averages: the mean of psi and the matrix Sigma. And the conditional expectation m_psi becomes a regression: we regress psi(Y_i), centred, on X_i, for example with a decision tree, exactly as in gradient boosting. Reversing X and Y gives m_phi.

9. We can improve the gradient step using second-order information. With psi fixed, the loss is exactly quadratic in phi, with Hessian two Sigma_psi. Rescaling the gradient by the inverse Hessian gives a Newton step with a simple closed form: one minus eta times the current phi, plus eta times Sigma inverse times m_psi. So it is the same regression as before, only rescaled.

10. The algorithm alternates the two Newton updates. First we fix phi and update psi; then we fix the new psi and update phi. Each update uses the estimated Sigma and the regression we just saw. So each step adds a tree, and the result is a boosting expansion of trees on both sides.

11. Here is a simple example where we know the true kernel, a rank-three kernel. The learned kappa is close to the true one, and so are the singular values. The blocky pattern comes from the decision trees used in the updates.

12. Now let us see what the learned operator can do.

13. After fitting our method, we estimate the conditional CDF by applying the fitted operator to the indicator of y ≤ t: an average of the indicators weighted by kappa hat. From this CDF we build two kinds of 90% sets. The central interval, between the 5% and 95% quantiles. And the highest predictive density set, the HPD set, which keeps the values of y where the estimated density is highest, until it has 90% of the mass.

14. Our first example is a bimodal conditional law: given x, Y is a mixture of two Gaussians, and the weight and location of the two modes change with x. Only x1 and x2 matter; x3, x4 and x5 are noise.

15. On the left is the weight of the upper mode over the (x1, x2) plane, with four points A to D. On the right is the law of Y at those points: true in grey, ours in blue. Our model captures both modes, and below each plot are the 90% HPD sets. On test data, the HPD set covers 90% and the central interval 93%.

16. A set is only one thing we get. With the same fit, we can compute any conditional statistic. Knowing kappa gives regression: take f(y) = y, and we get the conditional mean, with no extra model. Here, on the bimodal example with one covariate, true in black and ours in blue.

17. The same fit gives the spread: with f equal to y and y², we get the conditional standard deviation. Again, no extra model is fitted.

18. Another advantage: since kappa treats x and y alike, the same fit also gives the operator in the other direction, the conditional expectation of any function u of X given Y = y. Note that X is multidimensional, so u can be any function of all the covariates. With an indicator, we get the conditional CDF of a covariate given the response, hence intervals and HPD sets. This is useful for inverse problems, where we ask which x are compatible with an observed y, and for simulation-based inference, where the same formula gives a posterior.

19. Back to the bimodal example, read in the other direction. We know x1 matters for Y: it sets the weight of the modes and the location of the lower mode. So the conditional mean of x1 given y must change with y, and the same kappa hat recovers it.

20. And we know x3 is noise: Y does not depend on x3, so its conditional mean given y is zero for every y. The same fit gives a flat curve at zero.

21. * Another feature of this operator view is that we can check independence. X and Y are independent exactly when kappa equals one everywhere. We can use this to test each covariate: Y is independent of X_j exactly when the average of kappa, given X_j = t, equals one. On the right is this quantity on a grid of t and y, for x1, which enters the law, and x3, which is noise; white means one. The truth for x1 has strong structure and ours reproduces it, while for x3 both are essentially white. Our model identifies that x3 is independent of Y.

22. Our second example is a ring. X and Y are one-dimensional, and given x, Y sits on one of the two arcs of a noisy circle, at plus or minus r(x). The middle of the ring is empty, so a central interval must cover it, while an HPD set need not.

23. Both conditionals come from kappa: p(y given x) is p(y) times kappa, and p(x given y) is p(x) times kappa. So one fit gives both directions. On top is the truth, at the bottom our estimates. Given x, Y sits on two arcs; given y, X sits on two symmetric points. Our model recovers the ring in both directions.

24. And some conditional statistics on the ring. The two arcs are symmetric, so the conditional mean of Y is zero for every x: a regression sees nothing here. Our fit recovers this flat line.

25. But another query shows the ring. With f(y) = |y| in the same fit, we get the distance of the arcs from zero, the radius, which is largest at x = 0.

26. To summarise: one fit of kappa, by functional Newton steps where each step is a tree regression. With it we get uncertainty quantification, since indicators give the conditional CDF, hence intervals and HPD sets. We get many queries, the mean and the spread, in both directions, Y given X and X given Y, from the same kappa hat. And we can check independence: Y is independent of X_j exactly when the average of kappa given X_j is one. In the paper we have more experiments and comparisons with other methods.

27. Thank you very much! The QR code on the left is the arXiv version of this work, and the one on the right is our graduate programme in Brazil, in case someone wants to work with us in São Carlos.

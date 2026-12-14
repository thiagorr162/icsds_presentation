0. Hi everybody. Today I want to talk about a method for operator learning, and about how we can use it for uncertainty quantification.

1. The operator we want to learn today is the conditional expectation operator. It takes as input a function g of y, and outputs a function of x: the conditional expectation of g(Y) given X = x. As in the standard supervised learning setting, we don't have access to the population distribution; we only observe a finite sample of pairs (X, Y). The first part of this talk is about how to learn this operator from data.

2. In the second part, I'll talk about how to use this operator for uncertainty quantification. The idea is simple: if we know E, we can plug in different functions g. An indicator gives conditional probabilities, an indicator of y ≤ t gives the conditional CDF, from it we get prediction intervals, and y and y² give the mean and the variance. One operator answers all these queries.

3. So, how can we learn E? First, we assume that E is compact with finite Hilbert–Schmidt norm. Then we can think of E as an infinite-dimensional matrix, and, just as with matrices, it has a singular value decomposition: a sum of rank-one operators, built from orthonormal bases phi and psi, weighted by singular values. In practice, what we learn is the truncation of this sum to the leading d terms, exactly as we would do with a truncated SVD of a matrix.

4. Instead of learning this sum of tensor products directly, we simplify the problem. E can be written as an integral against a kernel kappa, the density ratio between the joint distribution and the product of the marginals. Kappa inherits the SVD of E, now as a sum of products of functions. After truncating and absorbing the singular values into phi and psi, kappa is approximately one plus phi(x) transpose psi(y).

5. So our problem is to find phi and psi that minimise the squared error to the true kernel. This looks hard, because we don't know kappa, but up to a constant this error equals the loss L on the slide, and L only involves expectations we can estimate from data. So our objective is to minimise L.

6. To minimise L, we borrow the idea of gradient boosting: functional gradient descent. Starting from a guess phi_t, we move it in the direction in which L decreases, and since we need both phi and psi, we alternate: first phi, then psi. For this, we need the functional gradient of L with respect to phi and to psi.

7. This is easy: we compute the Gateaux derivative of L and get a simple formula for the gradient. It depends on the current phi and psi, on their covariance matrices Sigma, which we estimate from the data, and on a conditional mean, E of psi(Y) given X. Just as in gradient boosting, this conditional mean is a regression: for example, a decision tree trained to predict psi(Y_i) from X_i.

8. We can go further and compute the Hessian of L. Its blocks are constant matrices, so the Newton step has a closed form. The nice part is that the Newton step is the same regression as before, only rescaled by the inverse of Sigma. So each step still adds one tree, and the result is a boosting expansion of trees on both sides.

9. This is the full algorithm: start from initial phi and psi, alternate Newton steps for phi and psi, each fitted with a tree, stop when the validation loss stops improving, and at the end change the basis to recover the singular decomposition.

10. Here is a simple example where we know the true kernel, a rank-three kernel. The learned kappa is close to the true one, and so are the singular values.

11. This closes the first part: how to learn the operator. Now, how do we use it for uncertainty quantification? After fitting our method on a dataset, we estimate the conditional CDF with this expression: apply the estimated operator to the indicator of y ≤ t. From the CDF we build two kinds of 90% sets: the central interval, between the 5% and 95% quantiles, and the highest predictive density set, the HPD set, which keeps the values of y where the estimated density is highest.

12. Our first example is a bimodal conditional distribution: given x, Y is a mixture of two Gaussians, and the weight and location of the modes change with x. Only x1 and x2 matter; x3, x4 and x5 are noise.

13. On the left is the weight of the upper mode over the (x1, x2) plane, with four points A to D. On the right is the law of Y at those points: true in grey, ours in blue. Our model captures both modes. Below each plot are the 90% HPD sets: the true one in grey and ours in blue.

14. Here are the results, with the 90% sets read directly from our estimated CDF, on test data. We report the coverage, the size, and the conditional coverage error, which we can compute exactly because we know the true distribution. Both sets cover at least 90%, but the HPD set is half the size of the central interval, with a lower conditional coverage error: for a bimodal law, the central interval wastes mass between the modes.

15. And a set is only one thing we get. With a single training stage, we can compute any conditional statistic. Here, on the bimodal example with one covariate, are the conditional mean, the conditional standard deviation and a tail probability, all from the same fit, with no refitting.

16. Another advantage: since we learn the density ratio kappa, which treats x and y alike, the same fit also gives the operator in the other direction: the conditional expectation of any f(X) given Y = y. Note that X is multidimensional, so f can be any function of all the covariates. With an indicator, we get the conditional CDF of a covariate given the response. This is useful for inverse problems, where we ask which x are compatible with an observed y, and for simulation-based inference, where the same formula gives a posterior.

17. Back to the bimodal example, read in the other direction. Here is the conditional mean of each covariate given y, true in black and ours in blue. For x1 and x2, which matter, the curves follow the truth. For the noise covariate, the curve is flat.

18. * Another feature of this operator view is that we can check independence. Note that X and Y are independent exactly when the joint density is the product of the marginals, that is, when kappa equals one everywhere. This extends to a single covariate X_j: since kappa is p(y given x) over p(y), averaging kappa over the other covariates gives p(y given X_j = t) over p(y). So Y is independent of X_j exactly when this average equals one, and we can test this for each covariate with the same fit.

19. Here is this quantity on a grid of t and y, for x1, which enters the law, and x3, which is noise. White means one, that is, independence. The truth for x1 has strong structure and ours reproduces it, while for x3 both are essentially white. Our model identifies that x3 is independent of Y.

20. Our second example is a ring. X and Y are one-dimensional, and the pair (X, Y) lies on a noisy circle, so given x, Y has two modes, at plus and minus r(x). The middle of the ring is empty.

21. Here is the true distribution, our estimate, and on the right the two 90% sets from the same fit: the HPD set in blue and the central interval in orange. The central interval has to cover the empty middle; the HPD set does not. Our model recovers the ring shape.

22. Here are the results for the ring. Both sets cover over 90%, and the HPD set, which leaves out the empty middle, is less than half the size of the central interval, with a lower conditional coverage error.

23. We can also read the ring in the other direction: X given Y is the same ring, cut horizontally, so it is also bimodal. With a single fit, we do uncertainty quantification both for Y given X and for X given Y.

24. And some conditional statistics. The mean of Y given x is zero for every x, because the two arcs cancel, so a regression sees nothing. But with the same fit, the mean of |Y| recovers the radius, and the probability that |Y| < 0.3 shows the empty middle of the ring.

25. To summarise: one fit of kappa, by functional Newton steps where each step is a tree regression, gives the whole conditional expectation operator. Uncertainty quantification is one query of this operator: the conditional CDF, hence intervals and HPD sets. The same fit answers other questions with no refitting, like moments and tail probabilities. All of this also holds in the other direction, for X given Y. And it lets us check independence: Y is independent of X_j exactly when the average of kappa over the other covariates is one. And in the paper we have more experiments and comparisons with other methods.

26. Thank you very much! The QR code on the left is the arXiv version of this work, and the one on the right is our graduate programme in Brazil, in case someone wants to work with us in São Carlos.

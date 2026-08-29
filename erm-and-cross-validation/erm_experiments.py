#################################
# Your name: Shai Ella Sosner
#################################

import numpy as np
import matplotlib.pyplot as plt
import intervals


class Assignment2(object):
    """Assignment 2 skeleton.

    Please use these function signatures for this assignment and submit this file, together with the intervals.py.
    """

    def sample_from_D(self, m):
        """Sample m data samples from D.
        Input: m - an integer, the size of the data sample.

        Returns: np.ndarray of shape (m,2) :
                A two dimensional array of size m that contains the pairs where drawn from the distribution P.
        """
        # TODO: Implement me
        x = np.random.uniform(0,1,m)

        p = np.zeros(m)
        p[(x <= 0.2) | ((x >= 0.4) & (x <= 0.6)) | (x >= 0.8)] = 0.8
        p[((x > 0.2) & (x < 0.4)) | ((x > 0.6) & (x < 0.8))] = 0.1

        y = np.random.binomial(1, p)

        return np.column_stack((x, y))




    def experiment_m_range_erm(self, m_first, m_last, step, k, T):
        """Runs the ERM algorithm.
        Calculates the empirical error and the true error.
        Plots the average empirical and true errors.
        Input: m_first - an integer, the smallest size of the data sample in the range.
               m_last - an integer, the largest size of the data sample in the range.
               step - an integer, the difference between the size of m in each loop.
               k - an integer, the maximum number of intervals.
               T - an integer, the number of times the experiment is performed.

        Returns: np.ndarray of shape (n_steps,2).
            A two dimensional array that contains the average empirical error
            and the average true error for each m in the range accordingly.
        """
        # TODO: Implement the loop
        ms = list(range(m_first, m_last + 1, step))
        empirical_avgs_list = []
        true_avgs_list = []

        for m in ms:
            emp_sum = 0.0
            true_sum = 0.0

            for i in range(T):
                S = self.sample_from_D(m) #S now represents an array with column for x's and y's that were selected with the given distribution in question (a)
                xs = S[:, 0] # take all the rows in S ":", take the first column only "0" which represents X's
                ys = S[:, 1]

                #In order to use the ERM-intervals algo, we have to provide sorted values of Xs
                sorted_xvalues_by_indexs = np.argsort(xs) #return the right sorting according to indexes
                xs = xs[sorted_xvalues_by_indexs]
                ys = ys[sorted_xvalues_by_indexs] #sort the tagged values according as well

                intervals_with_lowest_empiric_error_by_ERM, error_count = intervals.find_best_interval(xs, ys, k)

                empirical_err = error_count / m
                true_err = self.true_error_crossed_with_real_distribution(intervals_with_lowest_empiric_error_by_ERM)  # <-- rename if needed

                emp_sum += empirical_err
                true_sum += true_err
            empirical_avgs_list.append(emp_sum / T)
            true_avgs_list.append(true_sum / T)

        # Plot
        plt.figure()
        plt.plot(ms, empirical_avgs_list, label="Empirical error")
        plt.plot(ms, true_avgs_list, label="True error")
        plt.xlabel("m (sample size)")
        plt.ylabel("error")
        plt.title(f"ERM with k={k}, averaged over T={T}")
        plt.legend()
        plt.grid(True)
        plt.show()
        plt.close()

        # Return results matrix (n_steps, 2)
        return np.column_stack((empirical_avgs_list, true_avgs_list))

    ##############################################3

#################################

    def experiment_k_range_erm(self, m, k_first, k_last, step):
        """Finds the best hypothesis for k= 1,2,...,10.
        Plots the empirical and true errors as a function of k.
        Input: m - an integer, the size of the data sample.
               k_first - an integer, the maximum number of intervals in the first experiment.
               m_last - an integer, the maximum number of intervals in the last experiment.
               step - an integer, the difference between the size of k in each experiment.

        Returns: The best k value (an integer) according to the ERM algorithm.
        """
        # TODO: Implement the loop
        # draw ONE sample of size m

        ks = list(range(k_first, k_last + 1, step))
        emp_error_for_h_chosen_by_ERM_with_k = []
        true_error_for_h_chosen_by_ERM_with_k = []

        S = self.sample_from_D(m)
        xs = S[:, 0]
        ys = S[:, 1]

        # sort by x for ERM
        idx = np.argsort(xs)
        xs = xs[idx]
        ys = ys[idx]

        for k in ks:
            best_intervals, error_count = intervals.find_best_interval(xs, ys, k)

            emp_error_for_this_k = error_count / m
            true_err_for_this_k = self.true_error_crossed_with_real_distribution(best_intervals)  # rename if needed

            emp_error_for_h_chosen_by_ERM_with_k.append(emp_error_for_this_k )
            true_error_for_h_chosen_by_ERM_with_k.append(true_err_for_this_k)

        # plot
        plt.figure()
        plt.plot(ks, emp_error_for_h_chosen_by_ERM_with_k, label="Empirical error")
        plt.plot(ks, true_error_for_h_chosen_by_ERM_with_k, label="True error")
        plt.xlabel("k (max intervals)")
        plt.ylabel("error")
        plt.title(f"Empirical vs True Error, m={m}")
        plt.legend()
        plt.grid(True)
        plt.show()
        plt.close()

        # k* is the k with smallest empirical error
        best_k = ks[int(np.argmin(emp_error_for_h_chosen_by_ERM_with_k))]
        return best_k


    def cross_validation(self, m):
        """Finds a k that gives a good test error.
        Input: m - an integer, the size of the data sample.

        Returns: The best k value (an integer) found by the cross validation algorithm.
        """
        # TODO: Implement me
        # draw ONE dataset
        S = self.sample_from_D(m)
        xs = S[:, 0]
        ys = S[:, 1]

        # random split indices: 80% train, 20% validation
        perm = np.random.permutation(m)
        train_size = int(0.8 * m)
        training_indexes = perm[:train_size]
        validtion_index = perm[train_size:]

        x_train, y_train = xs[training_indexes], ys[training_indexes]
        x_val, y_val = xs[validtion_index], ys[validtion_index]

        # sort train for ERM
        train_sort = np.argsort(x_train)
        x_train = x_train[train_sort]
        y_train = y_train[train_sort]

        ks = list(range(1, 11))
        val_errors = []

        for k in ks:
            best_intervals, _ = intervals.find_best_interval(x_train, y_train, k)

            # empirical error on validation set
            # predict 1 if x in union of intervals else 0
            preds = np.zeros_like(x_val, dtype=int)
            for (l, u) in best_intervals:
                preds[(x_val >= l) & (x_val <= u)] = 1

            val_err = np.mean(preds != y_val)
            val_errors.append(val_err)

        best_k = ks[int(np.argmin(val_errors))]

        # optional plot of validation error vs k
        plt.figure()
        plt.plot(ks, val_errors, marker="o")
        plt.xlabel("k (max intervals)")
        plt.ylabel("validation error")
        plt.title(f"Holdout Validation Error, m={m}")
        plt.grid(True)
        plt.show()
        plt.close()

        return best_k

    #################################
    # Place for additional methods
    def true_error_crossed_with_real_distribution(self, intervals_list):
        """
        Compute the true error e_P(h_I) analytically.
        intervals_list: list of (l, u) tuples, disjoint, 0<=l<=u<=1
        Returns: float in [0,1]
        """

        # The 5 segments of [0,1] with their P(y=1|x)
        segments = [
            (0.0, 0.2, 0.8),
            (0.2, 0.4, 0.1),
            (0.4, 0.6, 0.8),
            (0.6, 0.8, 0.1),
            (0.8, 1.0, 0.8)
        ]

        covered = np.zeros(5)
        for i in range(len(segments)):
            for (l, u) in intervals_list:
                covered[i] += max(0.0, min(segments[i][1], u) - max(segments[i][0], l))

        sum_of_total_error = 0.0

        for i in range(len(covered)):
            p = segments[i][2]
            covered_overall = covered[i]
            not_covered = (segments[i][1] - segments[i][0]) - covered_overall #the length of the interval minus its covered area
            sum_of_total_error += ((1-p)*covered_overall + p*not_covered)

        return sum_of_total_error

    #################################

if __name__ == '__main__':
    ass = Assignment2()
    print("Running experiment m...")
    ass.experiment_m_range_erm(10, 100, 5, 3, 100)

    print("Running experiment k...")
    ass.experiment_k_range_erm(1500, 1, 10, 1)

    print("Running cross validation...")
    ass.cross_validation(1500)


#if __name__ == '__main__':
  #  ass = Assignment2()
  #  ass.experiment_m_range_erm(10, 100, 5, 3, 100)
   # ass.experiment_k_range_erm(1500, 1, 10, 1)
   # ass.cross_validation(1500)

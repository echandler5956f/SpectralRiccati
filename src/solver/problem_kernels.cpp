#include "problem_kernels.hpp"

namespace sre
{
    namespace
    {
        constexpr const char *kProgram = "#include \"sre/recording/solver_program.cuh\"\n";
        constexpr const char *kModel = "sre::PointwiseProblem<sre::Model>";

        bool callsModel(const std::string &expression) { return expression.find(kModel) != std::string::npos; }
    } // namespace

    ProblemKernels::ProblemKernels(const ProblemSource &problem, const CompilerTarget &target,
                                   const std::filesystem::path &cache_root, const CompilationNotice &notice)
        : size_kernels_(kProgram + problem.declaration, target, cache_root, notice),
          model_kernels_(kProgram + problem.declaration + problem.definition, target, cache_root, notice)
    {
    }

    void ProblemKernels::require(const std::vector<std::string> &expressions)
    {
        std::vector<std::string> of_size, of_model;
        for (const std::string &expression : expressions)
            (callsModel(expression) ? of_model : of_size).push_back(expression);
        size_kernels_.require(of_size);
        model_kernels_.require(of_model);
    }

    const void *ProblemKernels::get(const std::string &expression) const
    {
        return (callsModel(expression) ? model_kernels_ : size_kernels_).get(expression);
    }
} // namespace sre

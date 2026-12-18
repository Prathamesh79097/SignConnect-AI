
package com.signconnect.dto;

import java.time.LocalDateTime;
import java.util.List;

public class LearningQuizDtos {

    public static class LessonResponse {
        private Long lessonId;
        private String title;
        private String description;
        private String level;
        private String topic;
        private String videoUrl;
        private String thumbnailUrl;

        public LessonResponse() {}

        public LessonResponse(
                Long lessonId, String title, String description,
                String level, String topic, String videoUrl,
                String thumbnailUrl
        ) {
            this.lessonId = lessonId;
            this.title = title;
            this.description = description;
            this.level = level;
            this.topic = topic;
            this.videoUrl = videoUrl;
            this.thumbnailUrl = thumbnailUrl;
        }

        public Long getLessonId() { return lessonId; }
        public String getTitle() { return title; }
        public String getDescription() { return description; }
        public String getLevel() { return level; }
        public String getTopic() { return topic; }
        public String getVideoUrl() { return videoUrl; }
        public String getThumbnailUrl() { return thumbnailUrl; }
    }

    public static class QuestionResponse {
        private Long questionId;
        private String questionText;
        private String optionA;
        private String optionB;
        private String optionC;
        private String optionD;

        public QuestionResponse() {}

        public QuestionResponse(
                Long questionId, String questionText,
                String optionA, String optionB,
                String optionC, String optionD
        ) {
            this.questionId = questionId;
            this.questionText = questionText;
            this.optionA = optionA;
            this.optionB = optionB;
            this.optionC = optionC;
            this.optionD = optionD;
        }

        public Long getQuestionId() { return questionId; }
        public String getQuestionText() { return questionText; }
        public String getOptionA() { return optionA; }
        public String getOptionB() { return optionB; }
        public String getOptionC() { return optionC; }
        public String getOptionD() { return optionD; }
    }

    public static class AnswerSubmission {
        private Long questionId;
        private String selectedAnswer;

        public AnswerSubmission() {}

        public Long getQuestionId() { return questionId; }
        public void setQuestionId(Long questionId) { this.questionId = questionId; }

        public String getSelectedAnswer() { return selectedAnswer; }
        public void setSelectedAnswer(String selectedAnswer) {
            this.selectedAnswer = selectedAnswer;
        }
    }

    public static class QuizSubmissionRequest {
        private Long lessonId;
        private List<AnswerSubmission> answers;

        public QuizSubmissionRequest() {}

        public Long getLessonId() { return lessonId; }
        public void setLessonId(Long lessonId) { this.lessonId = lessonId; }

        public List<AnswerSubmission> getAnswers() { return answers; }
        public void setAnswers(List<AnswerSubmission> answers) {
            this.answers = answers;
        }
    }

    public static class QuestionAnswerResult {
        private Long questionId;
        private String selectedAnswer;
        private String correctAnswer;
        private boolean correct;
        private String explanation;

        public QuestionAnswerResult(
                Long questionId, String selectedAnswer,
                String correctAnswer, boolean correct,
                String explanation
        ) {
            this.questionId = questionId;
            this.selectedAnswer = selectedAnswer;
            this.correctAnswer = correctAnswer;
            this.correct = correct;
            this.explanation = explanation;
        }

        public Long getQuestionId() { return questionId; }
        public String getSelectedAnswer() { return selectedAnswer; }
        public String getCorrectAnswer() { return correctAnswer; }
        public boolean isCorrect() { return correct; }
        public String getExplanation() { return explanation; }
    }

    public static class QuizSubmissionResponse {
        private Long resultId;
        private Long lessonId;
        private int totalQuestions;
        private int correctAnswers;
        private int score;
        private boolean passed;
        private List<QuestionAnswerResult> answers;
        private LocalDateTime completedAt;

        public QuizSubmissionResponse(
                Long resultId, Long lessonId,
                int totalQuestions, int correctAnswers,
                int score, boolean passed,
                List<QuestionAnswerResult> answers,
                LocalDateTime completedAt
        ) {
            this.resultId = resultId;
            this.lessonId = lessonId;
            this.totalQuestions = totalQuestions;
            this.correctAnswers = correctAnswers;
            this.score = score;
            this.passed = passed;
            this.answers = answers;
            this.completedAt = completedAt;
        }

        public Long getResultId() { return resultId; }
        public Long getLessonId() { return lessonId; }
        public int getTotalQuestions() { return totalQuestions; }
        public int getCorrectAnswers() { return correctAnswers; }
        public int getScore() { return score; }
        public boolean isPassed() { return passed; }
        public List<QuestionAnswerResult> getAnswers() { return answers; }
        public LocalDateTime getCompletedAt() { return completedAt; }
    }

    public static class QuizResultResponse {
        private Long resultId;
        private Long lessonId;
        private String lessonTitle;
        private int score;
        private int totalQuestions;
        private int correctAnswers;
        private boolean passed;
        private LocalDateTime completedAt;

        public QuizResultResponse(
                Long resultId, Long lessonId, String lessonTitle,
                int score, int totalQuestions, int correctAnswers,
                boolean passed, LocalDateTime completedAt
        ) {
            this.resultId = resultId;
            this.lessonId = lessonId;
            this.lessonTitle = lessonTitle;
            this.score = score;
            this.totalQuestions = totalQuestions;
            this.correctAnswers = correctAnswers;
            this.passed = passed;
            this.completedAt = completedAt;
        }

        public Long getResultId() { return resultId; }
        public Long getLessonId() { return lessonId; }
        public String getLessonTitle() { return lessonTitle; }
        public int getScore() { return score; }
        public int getTotalQuestions() { return totalQuestions; }
        public int getCorrectAnswers() { return correctAnswers; }
        public boolean isPassed() { return passed; }
        public LocalDateTime getCompletedAt() { return completedAt; }
    }
}

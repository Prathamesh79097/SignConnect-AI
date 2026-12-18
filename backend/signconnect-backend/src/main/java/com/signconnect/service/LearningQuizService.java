
package com.signconnect.service;

import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;

import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;

import com.signconnect.dto.LearningQuizDtos.*;
import com.signconnect.dto.LearningQuizDtos.AnswerSubmission;
import com.signconnect.dto.LearningQuizDtos.LessonResponse;
import com.signconnect.dto.LearningQuizDtos.QuestionAnswerResult;
import com.signconnect.dto.LearningQuizDtos.QuestionResponse;
import com.signconnect.dto.LearningQuizDtos.QuizResultResponse;
import com.signconnect.dto.LearningQuizDtos.QuizSubmissionRequest;
import com.signconnect.dto.LearningQuizDtos.QuizSubmissionResponse;
import com.signconnect.entity.Lesson;
import com.signconnect.entity.QuizQuestion;
import com.signconnect.entity.QuizResult;
import com.signconnect.entity.User;
import com.signconnect.repository.LessonRepository;
import com.signconnect.repository.QuizQuestionRepository;
import com.signconnect.repository.QuizResultRepository;
import com.signconnect.repository.UserRepository;

@Service
public class LearningQuizService {

    private final LessonRepository lessonRepository;
    private final QuizQuestionRepository questionRepository;
    private final QuizResultRepository resultRepository;
    private final UserRepository userRepository;

    public LearningQuizService(
            LessonRepository lessonRepository,
            QuizQuestionRepository questionRepository,
            QuizResultRepository resultRepository,
            UserRepository userRepository
    ) {
        this.lessonRepository = lessonRepository;
        this.questionRepository = questionRepository;
        this.resultRepository = resultRepository;
        this.userRepository = userRepository;
    }

    private User getUser(String email) {
        return userRepository.findByEmail(email)
                .orElseThrow(() -> new ResponseStatusException(
                        HttpStatus.NOT_FOUND, "User not found"
                ));
    }

    private Lesson getActiveLesson(Long lessonId) {
        Lesson lesson = lessonRepository.findById(lessonId)
                .orElseThrow(() -> new ResponseStatusException(
                        HttpStatus.NOT_FOUND, "ASL lesson not found"
                ));

        if (!Boolean.TRUE.equals(lesson.getActive())) {
            throw new ResponseStatusException(
                    HttpStatus.NOT_FOUND, "ASL lesson is not available"
            );
        }

        return lesson;
    }

    @Transactional(readOnly = true)
    public List<LessonResponse> getLessons() {
        return lessonRepository.findByActiveTrue()
                .stream()
                .map(lesson -> new LessonResponse(
                        lesson.getLessonId(),
                        lesson.getTitle(),
                        lesson.getDescription(),
                        lesson.getLevel(),
                        lesson.getTopic(),
                        lesson.getVideoUrl(),
                        lesson.getThumbnailUrl()
                ))
                .toList();
    }

    @Transactional(readOnly = true)
    public LessonResponse getLesson(Long lessonId) {
        Lesson lesson = getActiveLesson(lessonId);

        return new LessonResponse(
                lesson.getLessonId(),
                lesson.getTitle(),
                lesson.getDescription(),
                lesson.getLevel(),
                lesson.getTopic(),
                lesson.getVideoUrl(),
                lesson.getThumbnailUrl()
        );
    }

    @Transactional(readOnly = true)
    public List<QuestionResponse> getQuestions(Long lessonId) {
        getActiveLesson(lessonId);

        List<QuizQuestion> questions =
                questionRepository.findByLessonLessonId(lessonId);

        if (questions.isEmpty()) {
            throw new ResponseStatusException(
                    HttpStatus.NOT_FOUND,
                    "No quiz questions are available for this ASL lesson"
            );
        }

        return questions.stream()
                .map(question -> new QuestionResponse(
                        question.getQuestionId(),
                        question.getQuestionText(),
                        question.getOptionA(),
                        question.getOptionB(),
                        question.getOptionC(),
                        question.getOptionD()
                ))
                .toList();
    }

    @Transactional
    public QuizSubmissionResponse submitQuiz(
            String email,
            QuizSubmissionRequest request
    ) {
        if (request == null || request.getLessonId() == null ||
                request.getAnswers() == null ||
                request.getAnswers().isEmpty()) {
            throw new ResponseStatusException(
                    HttpStatus.BAD_REQUEST,
                    "Lesson ID and submitted answers are required"
            );
        }

        User user = getUser(email);
        Lesson lesson = getActiveLesson(request.getLessonId());

        List<QuizQuestion> questions =
                questionRepository.findByLessonLessonId(lesson.getLessonId());

        if (questions.isEmpty()) {
            throw new ResponseStatusException(
                    HttpStatus.BAD_REQUEST,
                    "This lesson has no quiz questions"
            );
        }

        Map<Long, QuizQuestion> questionMap = questions.stream()
                .collect(Collectors.toMap(
                        QuizQuestion::getQuestionId,
                        question -> question
                ));

        Set<Long> submittedIds = new HashSet<>();
        List<QuestionAnswerResult> answerResults = new ArrayList<>();

        int correctCount = 0;

        for (AnswerSubmission answer : request.getAnswers()) {

            if (answer.getQuestionId() == null ||
                    answer.getSelectedAnswer() == null) {
                throw new ResponseStatusException(
                        HttpStatus.BAD_REQUEST,
                        "Every answer must contain a question ID and selection"
                );
            }

            String selected = answer.getSelectedAnswer()
                    .trim()
                    .toUpperCase(Locale.ROOT);

            if (!List.of("A", "B", "C", "D").contains(selected)) {
                throw new ResponseStatusException(
                        HttpStatus.BAD_REQUEST,
                        "Answer must be A, B, C, or D"
                );
            }

            if (!submittedIds.add(answer.getQuestionId())) {
                throw new ResponseStatusException(
                        HttpStatus.BAD_REQUEST,
                        "Duplicate question submission"
                );
            }

            QuizQuestion question =
                    questionMap.get(answer.getQuestionId());

            if (question == null) {
                throw new ResponseStatusException(
                        HttpStatus.BAD_REQUEST,
                        "Submitted question does not belong to this lesson"
                );
            }

            String correct = question.getCorrectOption()
                    .trim()
                    .toUpperCase(Locale.ROOT);

            boolean isCorrect = selected.equals(correct);

            if (isCorrect) {
                correctCount++;
            }

            answerResults.add(new QuestionAnswerResult(
                    question.getQuestionId(),
                    selected,
                    correct,
                    isCorrect,
                    question.getExplanation()
            ));
        }

        if (submittedIds.size() != questions.size()) {
            throw new ResponseStatusException(
                    HttpStatus.BAD_REQUEST,
                    "Please submit an answer for every quiz question"
            );
        }

        int total = questions.size();
        int score = (int) Math.round((correctCount * 100.0) / total);
        boolean passed = score >= 60;

        QuizResult result = new QuizResult();
        result.setUserId(user.getUserId());
        result.setLesson(lesson);
        result.setScore(score);
        result.setTotalQuestions(total);
        result.setCorrectAnswers(correctCount);
        result.setPassed(passed);
        result.setCompletedAt(LocalDateTime.now());

        QuizResult saved = resultRepository.save(result);

        return new QuizSubmissionResponse(
                saved.getResultId(),
                lesson.getLessonId(),
                total,
                correctCount,
                score,
                passed,
                answerResults,
                saved.getCompletedAt()
        );
    }

    @Transactional(readOnly = true)
    public List<QuizResultResponse> getUserResults(String email) {
        User user = getUser(email);

        return resultRepository
                .findByUserIdOrderByCompletedAtDesc(user.getUserId())
                .stream()
                .map(result -> new QuizResultResponse(
                        result.getResultId(),
                        result.getLesson().getLessonId(),
                        result.getLesson().getTitle(),
                        result.getScore(),
                        result.getTotalQuestions(),
                        result.getCorrectAnswers(),
                        result.getPassed(),
                        result.getCompletedAt()
                ))
                .toList();
    }
}


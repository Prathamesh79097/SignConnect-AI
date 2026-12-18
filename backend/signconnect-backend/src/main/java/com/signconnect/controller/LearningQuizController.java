
package com.signconnect.controller;

import java.util.List;

import org.springframework.http.ResponseEntity;
import org.springframework.security.core.Authentication;
import org.springframework.web.bind.annotation.CrossOrigin;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import com.signconnect.dto.LearningQuizDtos.*;
import com.signconnect.dto.LearningQuizDtos.LessonResponse;
import com.signconnect.dto.LearningQuizDtos.QuestionResponse;
import com.signconnect.dto.LearningQuizDtos.QuizResultResponse;
import com.signconnect.dto.LearningQuizDtos.QuizSubmissionRequest;
import com.signconnect.dto.LearningQuizDtos.QuizSubmissionResponse;
import com.signconnect.service.LearningQuizService;

@RestController
@RequestMapping("/api/learning")
@CrossOrigin(origins = "*")
public class LearningQuizController {

    private final LearningQuizService learningQuizService;

    public LearningQuizController(LearningQuizService learningQuizService) {
        this.learningQuizService = learningQuizService;
    }

    @GetMapping("/lessons")
    public ResponseEntity<List<LessonResponse>> getLessons() {
        return ResponseEntity.ok(
                learningQuizService.getLessons()
        );
    }

    @GetMapping("/lessons/{lessonId}")
    public ResponseEntity<LessonResponse> getLesson(
            @PathVariable Long lessonId
    ) {
        return ResponseEntity.ok(
                learningQuizService.getLesson(lessonId)
        );
    }

    @GetMapping("/lessons/{lessonId}/questions")
    public ResponseEntity<List<QuestionResponse>> getQuestions(
            @PathVariable Long lessonId
    ) {
        return ResponseEntity.ok(
                learningQuizService.getQuestions(lessonId)
        );
    }

    @PostMapping("/quiz/submit")
    public ResponseEntity<QuizSubmissionResponse> submitQuiz(
            Authentication authentication,
            @RequestBody QuizSubmissionRequest request
    ) {
        return ResponseEntity.ok(
                learningQuizService.submitQuiz(
                        authentication.getName(),
                        request
                )
        );
    }

    @GetMapping("/quiz/results")
    public ResponseEntity<List<QuizResultResponse>> getResults(
            Authentication authentication
    ) {
        return ResponseEntity.ok(
                learningQuizService.getUserResults(
                        authentication.getName()
                )
        );
    }
}
